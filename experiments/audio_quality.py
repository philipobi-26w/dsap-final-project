"""How much do noise, reverberation and a laptop microphone hurt, and does
pretraining on degraded copies of the background files help?

Two models per method and window: pretrained on the clean background files
(as the default), or on those plus one degraded copy of each (random room,
noise and microphone; ESC-50 folds 1-3, babble of background speakers,
coloured noise). Dev and eval conversations are scored clean and through five
fixed degradations (other rooms, ESC-50 folds 4-5). Thresholds are tuned once
on the pooled dev conversations of all conditions (the condition is unknown
live), and for comparison on clean dev only. Also reports the EER of
single-speaker windows within each conversation.

``--vad`` picks the speech detector (default Silero, as deployed; ``energy``
with ``--methods ubm plda --windows 1.5 3`` reproduces the first run, in
``data/experiments/audio-quality``). By default only the pinned setting
(plda, 1.5 s) is fitted.

``--real DIR`` adds each ``*.wav`` there with an Audacity label file of the
same name (``start<TAB>end<TAB>speaker`` per line) as a scored-only condition.
"""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from itertools import product
from pathlib import Path

import joblib
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from numpy.typing import NDArray

from speakerid.augment import (
    degrade_conversation,
    esc50_clips,
    extract_augmented,
    stream_degraded,
)
from speakerid.conversations import frame_truth, render
from speakerid.data import list_utterances, load_audio, split_speakers
from speakerid.embedding import fit_embedder, fit_ubm, voiced_frames
from speakerid.evaluation import conversation_eer
from speakerid.features import stream_features
from speakerid.protocol import (
    MODES,
    AugmentConfig,
    Conversation,
    Degradation,
    ExperimentConfig,
    FeatureConfig,
    NoisePool,
    Recordings,
    SpeakerGroups,
    Step,
    VoicedFrames,
)
from speakerid.testing import embed_recordings, load_recordings, score_mode
from speakerid.training import load_background, tune_clustering

RESULTS_DIRS = {
    "energy": Path("data/experiments/audio-quality"),
    "silero": Path("data/experiments/audio-quality-silero"),
}
EXAMPLES_DIR = Path("data/scratch/audio-quality")

CONDITIONS = {
    "clean": Degradation(),
    "noise-15": Degradation(snr_db=15.0),
    "noise-5": Degradation(snr_db=5.0),
    "reverb": Degradation(rt60_s=0.7),
    "laptop": Degradation(laptop=True),
    "all": Degradation(rt60_s=0.5, snr_db=15.0, laptop=True),
}
TRAIN_FOLDS, TEST_FOLDS = (1, 2, 3), (4, 5)
# Seeds the test rooms, noise and microphones (pretraining copies use
# AugmentConfig.seed and their own hashes).
TEST_SEED = 1
METHODS = ("plda",)
WINDOWS_S = (1.5,)


def degraded(
    clean: Recordings,
    degradation: Degradation,
    pool: NoisePool,
    config: ExperimentConfig,
    *,
    with_audio: bool = False,
) -> Recordings:
    """The clean recordings through ``degradation``; ``with_audio`` also keeps
    the degraded waveforms (the Silero VAD needs them)."""
    if degradation == Degradation():
        return clean
    frames = stream_degraded(
        clean.conversations,
        degradation,
        pool,
        config.features,
        seed=TEST_SEED,
        cache_dir=config.cache_dir,
    )
    truth = tuple(
        frame_truth(c, f.n_frames, config.features.hop_s)
        for c, f in zip(clean.conversations, frames, strict=True)
    )
    audio = ()
    if with_audio:
        audio = tuple(
            joblib.Parallel(n_jobs=-1)(
                joblib.delayed(degrade_conversation)(
                    c,
                    degradation,
                    pool,
                    config.features.sample_rate,
                    seed=TEST_SEED,
                )
                for c in clean.conversations
            )
        )
    return Recordings(clean.conversations, frames, truth, audio)


def pooled(parts: Sequence[Recordings]) -> Recordings:
    return Recordings(
        tuple(c for p in parts for c in p.conversations),
        tuple(f for p in parts for f in p.frames),
        tuple(t for p in parts for t in p.truth),
        # Waveforms only if every part has them (else the energy VAD is used).
        tuple(a for p in parts for a in p.audio) if all(p.audio for p in parts) else (),
    )


def label_truth(labels: Path, n_frames: int, hop_s: float) -> NDArray[np.str_]:
    table = pd.read_csv(
        labels, sep="\t", header=None, names=["start_s", "end_s", "speaker"]
    )
    centres = np.arange(n_frames) * hop_s
    truth = np.full(n_frames, "", dtype=f"<U{table['speaker'].str.len().max()}")
    for start_s, end_s, speaker in zip(
        table["start_s"], table["end_s"], table["speaker"], strict=True
    ):
        truth[(centres >= start_s) & (centres < end_s)] = speaker
    return truth


def real_recordings(directory: Path, features: FeatureConfig) -> Recordings:
    """Labelled real recordings; they have no Conversation layout."""
    frames, truth, audio = [], [], []
    for wav in sorted(directory.glob("*.wav")):
        signal = load_audio(wav, features.sample_rate)
        f = stream_features(signal, features)
        frames.append(f)
        truth.append(label_truth(wav.with_suffix(".txt"), f.n_frames, features.hop_s))
        audio.append(signal)
    if not frames:
        msg = f"no .wav files in {directory}"
        raise FileNotFoundError(msg)
    return Recordings((), tuple(frames), tuple(truth), tuple(audio))


def save_examples(
    conversation: Conversation, pool: NoisePool, features: FeatureConfig
) -> None:
    """Each condition of one conversation as WAV, and their spectrograms."""
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    rate = features.sample_rate
    figure, axes = plt.subplots(len(CONDITIONS), 1, figsize=(10, 2 * len(CONDITIONS)))
    for axis, (name, degradation) in zip(axes, CONDITIONS.items(), strict=True):
        audio = (
            render(conversation, rate)
            if degradation == Degradation()
            else degrade_conversation(
                conversation, degradation, pool, rate, seed=TEST_SEED
            )
        )
        sf.write(EXAMPLES_DIR / f"{name}.wav", audio, rate)
        excerpt = audio[: 20 * rate]
        axis.specgram(excerpt, NFFT=512, Fs=rate, noverlap=384, cmap="magma")
        axis.set_ylabel(name)
    figure.tight_layout()
    figure.savefig(EXAMPLES_DIR / "spectrograms.png", dpi=80)
    plt.close(figure)


def augmented_copies(
    config: ExperimentConfig, groups: SpeakerGroups
) -> list[VoicedFrames]:
    """Degraded copies of the background files (random rooms, ESC-50 folds 1-3,
    babble, coloured noise, laptop microphones), labelled with their speaker."""
    augment = AugmentConfig()
    utterances = list_utterances(
        groups.background,
        config.data,
        files_per_speaker=config.data.background_files_per_speaker,
    )
    pool = NoisePool(esc50_clips(augment.esc50_root, TRAIN_FOLDS), babble=utterances)
    print(f"degrading {len(utterances)} background files", flush=True)
    copies: list[VoicedFrames] = []
    for copy in range(augment.copies):
        frames = extract_augmented(
            utterances,
            augment,
            pool,
            config.features,
            copy=copy,
            cache_dir=config.cache_dir,
        )
        copies += [
            voiced_frames(f, u.speaker, config.vad)
            for u, f in zip(utterances, frames, strict=True)
        ]
    return copies


def concat_steps(parts: Sequence[list[list[Step]]]) -> list[list[Step]]:
    return [s for part in parts for s in part]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, help="folder of labelled recordings")
    parser.add_argument("--vad", choices=["silero", "energy"], default="silero")
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--windows", nargs="+", type=float, default=list(WINDOWS_S))
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()

    results_dir: Path = args.results_dir or RESULTS_DIRS[args.vad]
    results_dir.mkdir(parents=True, exist_ok=True)
    config = replace(
        ExperimentConfig(), vad=replace(ExperimentConfig().vad, method=args.vad)
    )
    with_audio = args.vad == "silero"
    augment = AugmentConfig()
    hop_s = config.features.hop_s
    groups = split_speakers(config.data)

    test_pool = NoisePool(esc50_clips(augment.esc50_root, TEST_FOLDS))

    clean_background = load_background(config, groups)
    backgrounds = {
        "clean": list(clean_background),
        "augmented": list(clean_background) + augmented_copies(config, groups),
    }

    print("rendering the test conditions", flush=True)
    recordings: dict[tuple[str, str], Recordings] = {}
    for group, speakers in (("dev", groups.dev), ("eval", groups.eval)):
        clean = load_recordings(speakers, config)
        for condition, degradation in CONDITIONS.items():
            recordings[group, condition] = degraded(
                clean, degradation, test_pool, config, with_audio=with_audio
            )
    save_examples(
        recordings["eval", "clean"].conversations[0], test_pool, config.features
    )
    if args.real is not None:
        recordings["real", "real"] = real_recordings(args.real, config.features)

    der_rows, eer_rows = [], []
    for model, background in backgrounds.items():
        ubm = fit_ubm(background, config.embedding)
        for method, window_s in product(args.methods, args.windows):
            embedding = replace(config.embedding, method=method, window_s=window_s)
            embedder = fit_embedder(background, embedding, hop_s=hop_s, ubm=ubm)
            steps = {
                key: embed_recordings(
                    r, embedder, features=config.features, vad=config.vad
                )
                for key, r in recordings.items()
            }
            dev_keys = [("dev", c) for c in CONDITIONS]
            tunings = {
                "pooled": tune_clustering(
                    embedder,
                    concat_steps([steps[k] for k in dev_keys]),
                    pooled([recordings[k] for k in dev_keys]),
                    config,
                ),
                "clean": tune_clustering(
                    embedder, steps["dev", "clean"], recordings["dev", "clean"], config
                ),
            }
            setting = {"model": model, "method": method, "window_s": window_s}
            for (group, condition), r in recordings.items():
                eer, n_windows = conversation_eer(
                    list(zip(steps[group, condition], r.truth, strict=True)),
                    embedder,
                    hop_s=hop_s,
                )
                eer_rows.append(
                    setting
                    | {"group": group, "condition": condition}
                    | {"eer": eer, "n_windows": n_windows}
                )
                for (tuned_on, clustering), mode in product(tunings.items(), MODES):
                    der_rows.append(
                        setting
                        | {
                            "tuned_on": tuned_on,
                            "group": group,
                            "condition": condition,
                            "mode": mode,
                        }
                        | score_mode(
                            mode,
                            embedder,
                            steps[group, condition],
                            r,
                            clustering,
                            hop_s=hop_s,
                        )
                    )
            pd.DataFrame(der_rows).to_csv(results_dir / "der.csv", index=False)
            pd.DataFrame(eer_rows).to_csv(results_dir / "eer.csv", index=False)
            summary = pd.DataFrame(der_rows)
            summary = summary[
                (summary["model"] == model)
                & (summary["method"] == method)
                & (summary["window_s"] == window_s)
                & (summary["tuned_on"] == "pooled")
                & (summary["group"] == "eval")
            ]
            print(
                f"{model} {method} {window_s} s, eval DER (pooled tuning):\n"
                + summary.pivot_table(
                    index="condition", columns="mode", values="der", sort=False
                ).to_string(float_format="{:.3f}".format),
                flush=True,
            )


if __name__ == "__main__":
    main()
