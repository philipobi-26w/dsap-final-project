"""Does PLDA (and LDA) gain from more background files per speaker?

Fits the embedders with 50 / 100 / 200 / all files per background speaker
(nested subsets; the UBM stays the one fitted on the default 100 files) and
reports the EER of single-speaker windows of the dev and eval speakers
(pairs from the same file are left out).
"""

import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from speakerid.data import list_utterances, split_speakers
from speakerid.embedding import (
    EmbeddingModel,
    file_windows,
    fit_embedder,
    fit_ubm,
    voiced_frames,
)
from speakerid.features import extract_files
from speakerid.protocol import ExperimentConfig, SpeakerGroups, Utterance, VoicedFrames

RESULTS_DIR = Path("data/experiments/background-size")

TEST_FILES = 20
SIZES = (50, 100, 200, None)
METHODS = ("lda", "ubm", "plda")
WINDOWS_S = (1.5, 3.0)


def voiced(
    utterances: tuple[Utterance, ...], config: ExperimentConfig
) -> list[VoicedFrames]:
    frames = extract_files(utterances, config.features, cache_dir=config.cache_dir)
    return [
        voiced_frames(f, u.speaker, config.vad)
        for u, f in zip(utterances, frames, strict=True)
    ]


def nested_background(
    config: ExperimentConfig, groups: SpeakerGroups
) -> dict[str, list[Utterance]]:
    base = list_utterances(groups.background, config.data, files_per_speaker=100)
    every = list_utterances(groups.background, config.data)
    rng = np.random.default_rng(1)
    chosen = {s: [u for u in base if u.speaker == s] for s in groups.background}
    taken = {u.path for u in base}
    rest = {
        s: [u for u in every if u.speaker == s and u.path not in taken] for s in chosen
    }
    for s in rest:
        rng.shuffle(rest[s])
    ordered = {s: chosen[s] + rest[s] for s in chosen}  # first 100 = default set
    return ordered


def eer(
    embedder: EmbeddingModel, test: Sequence[VoicedFrames], window_frames: int
) -> tuple[float, int]:
    vectors, speakers, files = [], [], []
    for i, file in enumerate(test):
        rows = (
            embedder.normalise(file.features) if len(file.features) else file.features
        )
        for window in file_windows(file, rows, window_frames=window_frames):
            vectors.append(embedder.embed(window))
            speakers.append(file.speaker)
            files.append(i)
    vectors = np.array(vectors)
    speakers, files = np.array(speakers), np.array(files)
    scores = embedder.similarity(vectors, vectors)
    upper = np.triu(np.ones_like(scores, dtype=bool), k=1)
    keep = upper & (files[:, None] != files[None, :])
    same = (speakers[:, None] == speakers[None, :])[keep]
    fpr, tpr, _ = roc_curve(same, scores[keep])
    fnr = 1 - tpr
    i = np.argmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2), len(vectors)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config = ExperimentConfig()
    groups = split_speakers(config.data)
    ordered = nested_background(config, groups)
    hop_s = config.features.hop_s

    t = time.time()
    all_utts = tuple(u for s in ordered for u in ordered[s])
    print(f"extracting {len(all_utts)} background files", flush=True)
    all_voiced = voiced(all_utts, config)
    by_path = {u.path: v for u, v in zip(all_utts, all_voiced, strict=True)}
    print(f"  {time.time() - t:.0f} s", flush=True)

    tests = {}
    for name, speakers in (("dev", groups.dev), ("eval", groups.eval)):
        utts = list_utterances(speakers, config.data, files_per_speaker=TEST_FILES)
        tests[name] = voiced(utts, config)

    default = [by_path[u.path] for s in ordered for u in ordered[s][:100]]
    ubm = fit_ubm(default, config.embedding)

    rows = []
    for size in SIZES:
        background = [
            by_path[u.path]
            for s in ordered
            for u in (ordered[s] if size is None else ordered[s][:size])
        ]
        for window_s in WINDOWS_S:
            for method in METHODS:
                t = time.time()
                embedding = replace(config.embedding, method=method, window_s=window_s)
                embedder = fit_embedder(background, embedding, hop_s=hop_s, ubm=ubm)
                row = {
                    "files_per_speaker": "all" if size is None else size,
                    "n_files": len(background),
                    "window_s": window_s,
                    "method": method,
                }
                for name, test in tests.items():
                    row[f"eer_{name}"], row[f"n_{name}"] = eer(
                        embedder, test, round(window_s / hop_s)
                    )
                row["fit_s"] = round(time.time() - t)
                rows.append(row)
                print(row, flush=True)
                pd.DataFrame(rows).to_csv(
                    RESULTS_DIR / "background_size.csv", index=False
                )
    print(pd.DataFrame(rows).to_string(), flush=True)


if __name__ == "__main__":
    main()
