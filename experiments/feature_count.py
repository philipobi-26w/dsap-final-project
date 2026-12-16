"""How do the number of MFCCs and the delta blocks affect accuracy?

Features are extracted once with 40 MFCCs (40 mel bands) + delta + delta-delta.
``librosa.feature.mfcc`` keeps the first ``n_mfcc`` rows of one DCT and deltas
are per coefficient, so every smaller setting is a column slice of that. For
each setting the UBM and embedders are refitted on the background speakers;
the EER of single-speaker windows (as in background-size) and the DER of the
dev-tuned online / delayed / spectral modes on eval conversations are
reported. Results are appended per setting, and rows already in the CSVs are
skipped, so an interrupted run can resume. ``--eer-methods stats`` adds the
plain-statistics EER without a UBM, conversations or DER.
"""

import argparse
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from speakerid.data import list_utterances, split_speakers
from speakerid.embedding import fit_embedder, fit_ubm, voiced_frames
from speakerid.evaluation import window_eer
from speakerid.features import extract_files
from speakerid.protocol import (
    MODES,
    ExperimentConfig,
    FeatureConfig,
    FrameFeatures,
    Recordings,
    Utterance,
    VoicedFrames,
)
from speakerid.testing import embed_recordings, load_recordings, score_mode
from speakerid.training import tune_clustering

RESULTS_DIR = Path("data/experiments/feature-count-v3")

SOURCE = FeatureConfig(n_mfcc=40, n_mels=40, delta_order=2)
N_MFCC = (13, 20, 30, 40)
DELTA_ORDERS = (0, 1, 2)
EER_METHODS = ("lda", "ubm", "plda")
UBM_METHODS = ("ubm", "plda")
DER_METHODS = ("ubm", "plda")
WINDOWS_S = (1.5, 3.0)
TEST_FILES = 20
# Columns after the cepstra in VoicedFrames.features: pitch, its delta, voicing.
N_PITCH_COLUMNS = 3


def cepstrum_columns(n_mfcc: int, delta_order: int) -> list[int]:
    """Columns of the source cepstra that a smaller setting keeps."""
    return [
        block * SOURCE.n_mfcc + k
        for block in range(delta_order + 1)
        for k in range(n_mfcc)
    ]


def slice_frames(frames: FrameFeatures, columns: list[int]) -> FrameFeatures:
    return replace(frames, mfcc=frames.mfcc[:, columns])


def slice_voiced(file: VoicedFrames, columns: list[int]) -> VoicedFrames:
    pitch = list(range(SOURCE.n_cepstra, SOURCE.n_cepstra + N_PITCH_COLUMNS))
    return replace(file, features=file.features[:, columns + pitch])


def voiced(
    utterances: tuple[Utterance, ...], config: ExperimentConfig
) -> list[VoicedFrames]:
    frames = extract_files(utterances, config.features, cache_dir=config.cache_dir)
    return [
        voiced_frames(f, u.speaker, config.vad)
        for u, f in zip(utterances, frames, strict=True)
    ]


def check_slicing(utterances: tuple[Utterance, ...], config: ExperimentConfig) -> None:
    """A slice equals a direct extraction with the smaller setting."""
    small = replace(SOURCE, n_mfcc=13, delta_order=1)
    columns = cepstrum_columns(13, 1)
    direct = extract_files(utterances, small, cache_dir=None)
    source = extract_files(utterances, SOURCE, cache_dir=config.cache_dir)
    for d, s in zip(direct, source, strict=True):
        # The cache stores float32, so cached and fresh values differ by ~1e-4.
        if not np.allclose(d.mfcc, s.mfcc[:, columns], rtol=1e-5, atol=1e-4):
            msg = "sliced cepstra differ from a direct extraction"
            raise AssertionError(msg)
    print(f"slicing checked on {len(utterances)} files", flush=True)


def done(path: Path) -> set[tuple[int, int]]:
    if not path.is_file():
        return set()
    table = pd.read_csv(path)
    return set(zip(table["n_mfcc"], table["delta_order"], strict=True))


def done_eer(path: Path) -> set[tuple[int, int, str, float]]:
    if not path.is_file():
        return set()
    table = pd.read_csv(path)
    return set(
        zip(
            table["n_mfcc"],
            table["delta_order"],
            table["method"],
            table["window_s"],
            strict=True,
        )
    )


def append(path: Path, rows: list[dict]) -> None:
    table = pd.DataFrame(rows)
    table.to_csv(path, mode="a", header=not path.is_file(), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=ExperimentConfig().cache_dir)
    parser.add_argument(
        "--eer-methods",
        nargs="+",
        choices=("stats", *EER_METHODS),
        default=list(EER_METHODS),
    )
    args = parser.parse_args()
    der_methods = [m for m in args.eer_methods if m in DER_METHODS]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    eer_path, der_path = args.results_dir / "eer.csv", args.results_dir / "der.csv"
    config = replace(ExperimentConfig(), features=SOURCE, cache_dir=args.cache_dir)
    groups = split_speakers(config.data)
    hop_s = SOURCE.hop_s

    background_utts = list_utterances(
        groups.background,
        config.data,
        files_per_speaker=config.data.background_files_per_speaker,
    )
    check_slicing(background_utts[:5], config)

    t = time.time()
    print(f"extracting {len(background_utts)} background files", flush=True)
    background = voiced(background_utts, config)
    tests = {
        name: voiced(
            list_utterances(speakers, config.data, files_per_speaker=TEST_FILES),
            config,
        )
        for name, speakers in (("dev", groups.dev), ("eval", groups.eval))
    }
    recordings = (
        {
            "dev": load_recordings(groups.dev, config),
            "eval": load_recordings(groups.eval, config),
        }
        if der_methods
        else {}
    )
    print(f"  features ready after {time.time() - t:.0f} s", flush=True)

    finished_eer, finished_der = done_eer(eer_path), done(der_path)
    for n_mfcc, delta_order in product(N_MFCC, DELTA_ORDERS):
        pending = [
            (method, window_s)
            for method, window_s in product(args.eer_methods, WINDOWS_S)
            if (n_mfcc, delta_order, method, window_s) not in finished_eer
            or (method in der_methods and (n_mfcc, delta_order) not in finished_der)
        ]
        if not pending:
            continue
        columns = cepstrum_columns(n_mfcc, delta_order)
        features = replace(SOURCE, n_mfcc=n_mfcc, delta_order=delta_order)
        run = replace(config, features=features)
        key = {
            "n_mfcc": n_mfcc,
            "delta_order": delta_order,
            "dims": len(columns) + N_PITCH_COLUMNS,
        }
        sliced_background = [slice_voiced(f, columns) for f in background]
        sliced_tests = {
            name: [slice_voiced(f, columns) for f in files]
            for name, files in tests.items()
        }
        sliced_recordings = {
            name: Recordings(
                r.conversations,
                tuple(slice_frames(f, columns) for f in r.frames),
                r.truth,
                r.audio,
            )
            for name, r in recordings.items()
        }
        ubm = None
        if any(method in UBM_METHODS for method, _ in pending):
            t = time.time()
            ubm = fit_ubm(sliced_background, config.embedding)
            print(f"{key}: UBM {time.time() - t:.0f} s", flush=True)

        eer_rows, der_rows = [], []
        for method, window_s in pending:
            t = time.time()
            embedding = replace(config.embedding, method=method, window_s=window_s)
            embedder = fit_embedder(sliced_background, embedding, hop_s=hop_s, ubm=ubm)
            row = key | {"method": method, "window_s": window_s}
            for name, files in sliced_tests.items():
                row[f"eer_{name}"], row[f"n_{name}"] = window_eer(
                    embedder, files, window_frames=round(window_s / hop_s)
                )
            row["fit_s"] = round(time.time() - t)
            if (n_mfcc, delta_order, method, window_s) not in finished_eer:
                eer_rows.append(row)
            print(row, flush=True)
            if method not in der_methods:
                continue

            steps = {
                name: embed_recordings(r, embedder, features=run.features, vad=run.vad)
                for name, r in sliced_recordings.items()
            }
            clustering = tune_clustering(
                embedder, steps["dev"], sliced_recordings["dev"], run
            )
            for mode, group in product(MODES, sliced_recordings):
                der_rows.append(
                    key
                    | {
                        "group": group,
                        "method": method,
                        "window_s": window_s,
                        "mode": mode,
                    }
                    | score_mode(
                        mode,
                        embedder,
                        steps[group],
                        sliced_recordings[group],
                        clustering,
                        hop_s=hop_s,
                    )
                )
                if group == "eval":
                    print(
                        f"  {method} {window_s} s {mode}: "
                        f"eval DER {der_rows[-1]['der']:.3f}",
                        flush=True,
                    )
        append(eer_path, eer_rows)
        append(der_path, der_rows)


if __name__ == "__main__":
    main()
