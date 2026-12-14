"""Does a pretrained VAD (Silero) fix the speech detection on bad audio?

The audio-quality experiment found that noise, reverberation and a laptop
microphone break the VAD before the embedding: the energy margin over the
noise floor misses speech, and the ZCR < 0.2 rule drops most voiced frames
after a high-pass and hiss. Four VADs, all with the clean-pretrained model:

    energy        energy over the noise floor; voiced = pitch & ZCR (default)
    energy-nozcr  energy over the noise floor; voiced = pitch
    silero        Silero speech;  voiced = pitch & ZCR & Silero speech
    silero-nozcr  Silero speech;  voiced = pitch & Silero speech

The background speakers' voiced frames follow the same ZCR rule. Silero runs
causally, chunk by chunk (32 ms) with its state, on the same audio as the
features. Test conditions, seeds and tuning are those of audio_quality.py.
"""

import argparse
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from audio_quality import CONDITIONS, TEST_FOLDS, TEST_SEED, degraded, pooled
from numpy.typing import NDArray
from silero_vad import load_silero_vad

from speakerid.augment import degrade_conversation, esc50_clips
from speakerid.conversations import render
from speakerid.data import split_speakers
from speakerid.embedding import fit_embedder, fit_ubm
from speakerid.protocol import (
    MODES,
    AugmentConfig,
    Conversation,
    Degradation,
    Embedder,
    ExperimentConfig,
    FrameFeatures,
    NoisePool,
    Recordings,
    Step,
    VadConfig,
    VadMasks,
)
from speakerid.streaming import embed_steps
from speakerid.testing import load_recordings, score_mode
from speakerid.training import load_background, tune_clustering
from speakerid.vad import Vad, voiced

RESULTS_DIR = Path("data/experiments/vad")

VARIANTS = ("energy", "energy-nozcr", "silero", "silero-nozcr")
SETTINGS = (("ubm", 1.5), ("plda", 3.0))
# Silero's streaming chunk at 16 kHz and its own hysteresis (speech starts at
# a probability of 0.5 and ends below 0.35).
CHUNK = 512
SPEECH_ON, SPEECH_OFF = 0.5, 0.35


# One model per worker process, loaded on first use. (A functools.cache
# wrapper defined in __main__ cannot be sent to joblib's workers.)
_models: list[torch.jit.ScriptModule] = []


def _silero() -> torch.jit.ScriptModule:
    if not _models:
        torch.set_num_threads(1)
        _models.append(load_silero_vad())
    return _models[0]


def silero_speech(
    audio: NDArray[np.float32], n_frames: int, sample_rate: int, hop_s: float
) -> tuple[NDArray[np.bool_], float]:
    """Silero's decision for every frame (the chunk holding the frame's
    centre), and the seconds it took."""
    start = time.perf_counter()
    model = _silero()
    model.reset_states()
    n_chunks = max(1, len(audio) // CHUNK)
    decisions = np.zeros(n_chunks, dtype=bool)
    speaking = False
    with torch.no_grad():
        for i in range(n_chunks):
            chunk = torch.from_numpy(audio[i * CHUNK : (i + 1) * CHUNK].copy())
            if len(chunk) < CHUNK:
                break
            p = float(model(chunk, sample_rate))
            speaking = p >= (SPEECH_OFF if speaking else SPEECH_ON)
            decisions[i] = speaking
    centres = np.arange(n_frames) * round(hop_s * sample_rate)
    chunk_of = np.minimum(centres // CHUNK, n_chunks - 1)
    return decisions[chunk_of], time.perf_counter() - start


def condition_audio(
    conversation: Conversation, degradation: Degradation, pool: NoisePool, rate: int
) -> NDArray[np.float32]:
    if degradation == Degradation():
        return render(conversation, rate)
    return degrade_conversation(conversation, degradation, pool, rate, seed=TEST_SEED)


def _silero_task(
    conversation: Conversation,
    degradation: Degradation,
    pool: NoisePool,
    n_frames: int,
    rate: int,
    hop_s: float,
) -> tuple[NDArray[np.bool_], float, float]:
    audio = condition_audio(conversation, degradation, pool, rate)
    speech, seconds = silero_speech(audio, n_frames, rate, hop_s)
    return speech, seconds, len(audio) / rate


def masks_for(
    variant: str, frames: FrameFeatures, silero: NDArray[np.bool_], vad: VadConfig
) -> VadMasks | None:
    """None: the built-in energy VAD of StepEmbedder."""
    if variant.startswith("energy"):
        return None
    return VadMasks(speech=silero, voiced=voiced(frames, vad) & silero)


def vad_config(variant: str, config: ExperimentConfig) -> VadConfig:
    return (
        replace(config.vad, max_zcr=None) if variant.endswith("nozcr") else config.vad
    )


def steps_of(
    recordings: Recordings,
    silero: list[NDArray[np.bool_]],
    variant: str,
    embedder: Embedder,
    config: ExperimentConfig,
) -> list[list[Step]]:
    vad = vad_config(variant, config)
    tasks = (
        joblib.delayed(embed_steps)(
            f,
            embedder,
            features=config.features,
            vad=vad,
            masks=masks_for(variant, f, s, vad),
        )
        for f, s in zip(recordings.frames, silero, strict=True)
    )
    return list(joblib.Parallel(n_jobs=-1)(tasks))


def check_masks_seam(
    recordings: Recordings, embedder: Embedder, config: ExperimentConfig
) -> None:
    """Passing the built-in VAD's own masks gives the same steps."""
    frames = recordings.frames[0]
    own = Vad(config.vad, config.features).masks(frames)
    a = embed_steps(frames, embedder, features=config.features, vad=config.vad)
    b = embed_steps(
        frames, embedder, features=config.features, vad=config.vad, masks=own
    )
    same = len(a) == len(b) and all(
        x.speech == y.speech
        and (
            (x.embedding is None and y.embedding is None)
            or (
                x.embedding is not None
                and y.embedding is not None
                and np.array_equal(x.embedding, y.embedding)
            )
        )
        for x, y in zip(a, b, strict=True)
    )
    if not same:
        msg = "steps differ with the VAD's own masks passed in"
        raise AssertionError(msg)
    print("mask seam checked", flush=True)


def vad_rows(
    recordings: Recordings,
    silero: list[NDArray[np.bool_]],
    config: ExperimentConfig,
) -> list[dict[str, float | str]]:
    """Per variant, pooled over the recordings: the share of talk its speech
    mask misses, the share of pauses it calls speech, and the share of talk
    with frames that get embedded."""
    rows = []
    for variant in VARIANTS:
        vad = vad_config(variant, config)
        talk = missed = pause = false_alarm = embedded = 0
        for frames, truth, s in zip(
            recordings.frames, recordings.truth, silero, strict=True
        ):
            masks = masks_for(variant, frames, s, vad) or Vad(
                vad, config.features
            ).masks(frames)
            is_talk = truth != ""
            talk += int(is_talk.sum())
            pause += int((~is_talk).sum())
            missed += int((is_talk & ~masks.speech).sum())
            false_alarm += int((~is_talk & masks.speech).sum())
            embedded += int((is_talk & masks.voiced).sum())
        rows.append(
            {
                "variant": variant,
                "missed": missed / talk,
                "false_alarm": false_alarm / pause,
                "voiced_share": embedded / talk,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ExperimentConfig().cache_dir)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # The built-in VAD stays the energy one here: the silero variants pass
    # their masks in, the energy variants are the baseline being beaten.
    config = replace(
        ExperimentConfig(),
        cache_dir=args.cache_dir,
        vad=replace(ExperimentConfig().vad, method="energy"),
    )
    hop_s, rate = config.features.hop_s, config.features.sample_rate
    groups = split_speakers(config.data)
    test_pool = NoisePool(esc50_clips(AugmentConfig().esc50_root, TEST_FOLDS))

    print("loading the test conditions", flush=True)
    recordings: dict[tuple[str, str], Recordings] = {}
    for group, speakers in (("dev", groups.dev), ("eval", groups.eval)):
        clean = load_recordings(speakers, config)
        for condition, degradation in CONDITIONS.items():
            recordings[group, condition] = degraded(
                clean, degradation, test_pool, config
            )

    print("running Silero", flush=True)
    silero: dict[tuple[str, str], list[NDArray[np.bool_]]] = {}
    seconds = audio_s = 0.0
    for (group, condition), r in recordings.items():
        results = joblib.Parallel(n_jobs=-1)(
            joblib.delayed(_silero_task)(
                c, CONDITIONS[condition], test_pool, f.n_frames, rate, hop_s
            )
            for c, f in zip(r.conversations, r.frames, strict=True)
        )
        silero[group, condition] = [m for m, _, _ in results]
        seconds += sum(s for _, s, _ in results)
        audio_s += sum(a for _, _, a in results)
    print(
        f"  Silero: {seconds:.0f} s for {audio_s / 3600:.2f} h of audio "
        f"({audio_s / seconds:.0f}x real time on one core)",
        flush=True,
    )

    vad_table = [
        {"group": g, "condition": c} | row
        for (g, c), r in recordings.items()
        for row in vad_rows(r, silero[g, c], config)
    ]
    pd.DataFrame(vad_table).to_csv(RESULTS_DIR / "vad.csv", index=False)
    print(
        pd.DataFrame(vad_table)
        .query("group == 'eval'")
        .pivot_table(
            index="condition",
            columns="variant",
            values=["missed", "false_alarm", "voiced_share"],
            sort=False,
        )
        .round(3)
        .to_string(),
        flush=True,
    )

    backgrounds = {
        rule: load_background(replace(config, vad=vad_config(rule, config)), groups)
        for rule in ("zcr", "nozcr")
    }
    der_rows = []
    dev_keys = [("dev", c) for c in CONDITIONS]
    for rule, background in backgrounds.items():
        ubm = fit_ubm(background, config.embedding)
        for method, window_s in SETTINGS:
            embedding = replace(config.embedding, method=method, window_s=window_s)
            embedder = fit_embedder(background, embedding, hop_s=hop_s, ubm=ubm)
            if rule == "zcr" and method == SETTINGS[0][0]:
                check_masks_seam(recordings["eval", "clean"], embedder, config)
            for variant in (
                v for v in VARIANTS if v.endswith("nozcr") == (rule == "nozcr")
            ):
                steps = {
                    key: steps_of(r, silero[key], variant, embedder, config)
                    for key, r in recordings.items()
                }
                tunings = {
                    "pooled": tune_clustering(
                        embedder,
                        [s for k in dev_keys for s in steps[k]],
                        pooled([recordings[k] for k in dev_keys]),
                        config,
                    ),
                    "clean": tune_clustering(
                        embedder,
                        steps["dev", "clean"],
                        recordings["dev", "clean"],
                        config,
                    ),
                }
                for (key, r), (tuned_on, clustering), mode in product(
                    recordings.items(), tunings.items(), MODES
                ):
                    der_rows.append(
                        {
                            "variant": variant,
                            "method": method,
                            "window_s": window_s,
                            "tuned_on": tuned_on,
                            "group": key[0],
                            "condition": key[1],
                            "mode": mode,
                        }
                        | score_mode(
                            mode, embedder, steps[key], r, clustering, hop_s=hop_s
                        )
                    )
                pd.DataFrame(der_rows).to_csv(RESULTS_DIR / "der.csv", index=False)
                table = pd.DataFrame(der_rows).query(
                    "variant == @variant and method == @method and "
                    "group == 'eval' and tuned_on == 'pooled'"
                )
                print(
                    f"{variant} {method} {window_s} s, eval DER (pooled tuning):\n"
                    + table.pivot_table(
                        index="condition", columns="mode", values="der", sort=False
                    ).to_string(float_format="{:.3f}".format),
                    flush=True,
                )


if __name__ == "__main__":
    main()
