"""Does a pretrained VAD (Silero) fix the speech detection on bad audio?

Noise, reverberation and a laptop microphone break an energy VAD before the
embedding: the energy margin over the noise floor misses speech, and the
ZCR < 0.2 rule drops most voiced frames after a high-pass and hiss. Four VADs,
all with the clean-pretrained model:

    energy        energy over the noise floor; voiced = pitch & ZCR
    energy-nozcr  energy over the noise floor; voiced = pitch
    silero        Silero speech; voiced = pitch & ZCR & Silero (the pipeline's VAD)
    silero-nozcr  Silero speech; voiced = pitch & Silero

The background speakers' voiced frames follow the same ZCR rule. Test
conditions, seeds and tuning are those of audio_quality.py.
"""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
from audio_quality import CONDITIONS, TEST_FOLDS, degraded, pooled
from augment import AugmentConfig, NoisePool, esc50_clips
from numpy.typing import NDArray
from scipy.signal import get_window

from speakerid.data import split_speakers
from speakerid.embedding import fit_embedder, fit_ubm
from speakerid.features import CHUNK_FRAMES
from speakerid.protocol import (
    MODES,
    Embedder,
    ExperimentConfig,
    FeatureConfig,
    FrameFeatures,
    Recordings,
    Step,
    VadConfig,
    VadMasks,
)
from speakerid.streaming import StepEmbedder
from speakerid.testing import load_recordings, score_mode
from speakerid.training import load_background, tune_clustering
from speakerid.vad import SileroVad, voiced

RESULTS_DIR = Path("data/experiments/vad")

VARIANTS = ("energy", "energy-nozcr", "silero", "silero-nozcr")
SETTINGS = (("ubm", 1.5), ("plda", 3.0))

# The energy VAD: speech is this far above the noise floor, a low quantile of
# the recent frame energies. The floor makes it independent of the gain.
MARGIN_DB = 12.0
FLOOR_QUANTILE = 0.05
HISTORY_S = 20.0
# Digital silence would give -inf dB; clamp it to a level no microphone reaches.
SILENCE_DB = -120.0


def energy_db(audio: NDArray[np.float32], config: FeatureConfig) -> NDArray[np.float64]:
    """Short-time energy on the frame grid of ``features.extract_features``."""
    n = config.frame_length
    window = get_window("hamming", n, fftbins=True)
    frames = librosa.util.frame(
        np.pad(audio, n // 2), frame_length=n, hop_length=config.hop_length
    )
    energy = np.sum((frames * window[:, np.newaxis]) ** 2, axis=0)
    return np.maximum(10 * np.log10(energy + 1e-30), SILENCE_DB)


def energy_speech(
    audio: NDArray[np.float32], config: FeatureConfig
) -> NDArray[np.bool_]:
    """Causal energy VAD; the floor is updated once per feature chunk."""
    level = energy_db(audio, config)
    history = round(HISTORY_S / config.hop_s)
    speech = np.empty(len(level), dtype=bool)
    for start in range(0, len(level), CHUNK_FRAMES):
        recent = level[max(0, start + 1 - history) : start + 1]
        chunk = slice(start, start + CHUNK_FRAMES)
        speech[chunk] = level[chunk] > np.quantile(recent, FLOOR_QUANTILE) + MARGIN_DB
    return speech


def variant_masks(
    variant: str,
    frames: FrameFeatures,
    audio: NDArray[np.float32],
    vad: VadConfig,
    features: FeatureConfig,
) -> VadMasks:
    if variant.startswith("energy"):
        speech = energy_speech(audio, features)[: frames.n_frames]
        return VadMasks(speech=speech, voiced=voiced(frames, vad))
    silero = SileroVad(vad, features)
    silero.push_audio(audio)
    silero.finish()
    return silero.masks(frames)


def vad_config(variant: str, config: ExperimentConfig) -> VadConfig:
    return (
        replace(config.vad, max_zcr=None) if variant.endswith("nozcr") else config.vad
    )


def recording_masks(
    recordings: Recordings, variant: str, config: ExperimentConfig
) -> list[VadMasks]:
    vad = vad_config(variant, config)
    tasks = (
        joblib.delayed(variant_masks)(variant, f, a, vad, config.features)
        for f, a in zip(recordings.frames, recordings.audio, strict=True)
    )
    return list(joblib.Parallel(n_jobs=-1)(tasks))


def masked_steps(
    frames: FrameFeatures, masks: VadMasks, embedder: Embedder, hop_s: float
) -> list[Step]:
    """``streaming.embed_steps`` with given masks."""
    stepper = StepEmbedder(embedder, hop_s=hop_s)
    return stepper.push(frames, masks) + stepper.flush()


def steps_of(
    recordings: Recordings, masks: list[VadMasks], embedder: Embedder, hop_s: float
) -> list[list[Step]]:
    tasks = (
        joblib.delayed(masked_steps)(f, m, embedder, hop_s)
        for f, m in zip(recordings.frames, masks, strict=True)
    )
    return list(joblib.Parallel(n_jobs=-1)(tasks))


def mask_row(
    truth: tuple[NDArray[np.str_], ...], masks: list[VadMasks]
) -> dict[str, float]:
    """Pooled over the recordings: the share of talk the speech mask misses,
    the share of pauses it calls speech, and the share of talk with frames
    that get embedded."""
    is_talk = np.concatenate(truth) != ""
    speech = np.concatenate([m.speech for m in masks])
    embedded = np.concatenate([m.voiced for m in masks])
    return {
        "missed": float(np.mean(~speech[is_talk])),
        "false_alarm": float(np.mean(speech[~is_talk])),
        "voiced_share": float(np.mean(embedded[is_talk])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ExperimentConfig().cache_dir)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config = replace(ExperimentConfig(), cache_dir=args.cache_dir)
    hop_s = config.features.hop_s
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

    print("running the VADs", flush=True)
    masks = {
        (key, variant): recording_masks(r, variant, config)
        for key, r in recordings.items()
        for variant in VARIANTS
    }
    vad_table = [
        {"group": group, "condition": condition, "variant": variant}
        | mask_row(r.truth, masks[(group, condition), variant])
        for (group, condition), r in recordings.items()
        for variant in VARIANTS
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
            for variant in (
                v for v in VARIANTS if v.endswith("nozcr") == (rule == "nozcr")
            ):
                steps = {
                    key: steps_of(r, masks[key, variant], embedder, hop_s)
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
