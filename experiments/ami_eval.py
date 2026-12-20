"""Score VCTK-trained/tuned models on real meetings (AMI).

All embedders and clustering settings come directly from VCTK-tuned
``<run>/model.joblib`` files (no AMI tuning). Frames where speakers overlap are
left out of every score (the pipeline gives one speaker per frame).

Subcommands, run from the project root:

- ``steps SPLIT --runs RUN...``: features, Silero VAD and steps of every excerpt
  of ``data/real/ami/SPLIT`` with each run's embedder, cached in CACHE_DIR;
- ``score SPLIT --runs RUN...``: score each run's VCTK-tuned settings on the
  cached split, per excerpt and pooled, into RESULTS_DIR.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from speakerid.data import load_audio
from speakerid.diarization import cluster
from speakerid.evaluation import frame_labels, score_diarization
from speakerid.features import stream_features
from speakerid.protocol import (
    MODES,
    ClusteringConfig,
    DiarizationScores,
    DiarizerModel,
    Mode,
    Step,
)
from speakerid.streaming import embed_steps
from speakerid.testing import parallel_map
from speakerid.training import read_model

EXCERPTS_DIR = Path("data/real/ami")
CACHE_DIR = Path("data/cache/ami-steps")
RESULTS_DIR = Path("data/experiments/ami-eval")


@dataclass(frozen=True)
class Excerpt:
    """One excerpt as one run's embedder sees it."""

    name: str
    steps: list[Step]
    truth: NDArray[np.str_]
    overlap: NDArray[np.bool_]


def read_labels(path: Path) -> pd.DataFrame:
    """Audacity's label track; its optional frequency lines start with a
    backslash and are skipped."""
    labels = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["start_s", "end_s", "speaker"],
        comment="\\",
        dtype={"speaker": str},
    )
    return labels.dropna(subset=["start_s", "end_s"]).fillna({"speaker": "?"})


def label_truth(
    labels: pd.DataFrame, n_frames: int, hop_s: float
) -> tuple[NDArray[np.str_], NDArray[np.bool_]]:
    """True speaker of every frame (centred at i * hop, as in
    ``conversations.frame_truth``), "" outside the labels; and where two or
    more speakers overlap. The pipeline gives one speaker per frame, so
    overlap is left out of the scores (the usual "ignore overlap" DER)."""
    centres = np.arange(n_frames) * hop_s
    truth = np.full(n_frames, "", dtype=object)
    overlap = np.zeros(n_frames, dtype=bool)
    for start, end, speaker in zip(
        labels["start_s"], labels["end_s"], labels["speaker"], strict=True
    ):
        inside = (centres >= start) & (centres < end)
        name = str(speaker).strip()
        overlap |= inside & (truth != "") & (truth != name)
        truth[inside] = name
    return truth.astype(str), overlap


def cached(split: str, run: Path) -> list[Excerpt]:
    folder = CACHE_DIR / split / run.name
    paths = sorted(folder.glob("*.joblib"))
    assert paths, f"no cached steps in {folder}"
    return [Excerpt(**joblib.load(path)) for path in paths]


# --- steps --------------------------------------------------------------------


def excerpt_steps(wav: Path, runs: list[Path]) -> None:
    models = [read_model(run / "model.joblib") for run in runs]
    features = models[0].features
    assert all(m.features == features for m in models), "runs differ in features"
    audio = load_audio(wav, sample_rate=features.sample_rate)
    frames = stream_features(audio, features)
    truth, overlap = label_truth(
        read_labels(wav.with_suffix(".txt")), frames.n_frames, features.hop_s
    )
    steps: list[Step] = []
    for run, model in zip(runs, models, strict=True):
        steps = embed_steps(
            frames, audio, model.embedder, features=features, vad=model.vad
        )
        out = CACHE_DIR / wav.parent.name / run.name / f"{wav.stem}.joblib"
        out.parent.mkdir(parents=True, exist_ok=True)
        # A dict, not an Excerpt: classes of __main__ don't pickle in workers.
        joblib.dump(
            {
                "name": wav.stem,
                "steps": steps,
                "truth": truth,
                "overlap": overlap,
            },
            out,
        )
    print(f"{wav.stem}: {len(steps)} steps", flush=True)


# --- scoring ------------------------------------------------------------------


def diarization(
    excerpt: Excerpt, model: DiarizerModel, mode: Mode, clustering: ClusteringConfig
) -> DiarizationScores:
    labels = cluster(mode, excerpt.steps, clustering, model.embedder)
    predicted = frame_labels(
        excerpt.steps, labels, len(excerpt.truth), model.features.hop_s
    )
    scored = ~excerpt.overlap
    return score_diarization(excerpt.truth[scored], predicted[scored])


def score_rows(
    excerpts: list[Excerpt], model: DiarizerModel, setting: dict[str, str | float]
) -> list[dict[str, str | float | int]]:
    def rows_of(excerpt: Excerpt) -> list[dict[str, str | float | int]]:
        rows = []
        for mode in MODES:
            d = diarization(excerpt, model, mode, model.clustering)
            rows.append(
                setting
                | {
                    "recording": excerpt.name,
                    "channel": excerpt.name.rsplit("-", 1)[1],
                    "mode": mode,
                    "speech_frames": d.speech,
                    "missed_frames": d.missed,
                    "false_alarm_frames": d.false_alarm,
                    "confusion_frames": d.confusion,
                    "true_speakers": d.true_speakers,
                    "predicted_speakers": d.predicted_speakers,
                }
            )
        return rows

    return [row for rows in parallel_map(rows_of, excerpts) for row in rows]


def pool(results: pd.DataFrame) -> pd.DataFrame:
    keys = ["channel", "method", "mode"]
    groups = results.groupby(keys)
    frames = groups[
        [
            "speech_frames",
            "missed_frames",
            "false_alarm_frames",
            "confusion_frames",
        ]
    ].sum()
    speech = frames["speech_frames"]
    return pd.DataFrame(
        {
            "excerpts": groups.size(),
            "der": (
                frames["missed_frames"]
                + frames["false_alarm_frames"]
                + frames["confusion_frames"]
            )
            / speech,
            "missed": frames["missed_frames"] / speech,
            "false_alarm": frames["false_alarm_frames"] / speech,
            "confusion": frames["confusion_frames"] / speech,
            "predicted_speakers": groups["predicted_speakers"].mean(),
            "true_speakers": groups["true_speakers"].mean(),
            "speaker_count_error": (
                (results["predicted_speakers"] - results["true_speakers"])
                .abs()
                .groupby([results[k] for k in keys])
                .mean()
            ),
        }
    ).reset_index()


def one_speaker_confusion(excerpts: list[Excerpt]) -> pd.Series:
    """Per channel: the confusion of labelling all speech as one speaker."""
    rows = []
    for e in excerpts:
        speech = pd.Series(e.truth[~e.overlap & (e.truth != "")])
        counts = speech.value_counts()
        rows.append((e.name.rsplit("-", 1)[1], counts.sum(), counts.iloc[0]))
    table = pd.DataFrame(rows, columns=["channel", "speech", "dominant"])
    sums = table.groupby("channel").sum()
    return 1 - sums["dominant"] / sums["speech"]


# --- main ---------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["steps", "score"])
    parser.add_argument(
        "split",
        nargs="?",
        default="eval",
        help="excerpt folder(s) under data/real/ami; score takes a comma list",
    )
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()

    if args.command == "steps":
        wavs = sorted((EXCERPTS_DIR / args.split).glob("*.wav"))
        joblib.Parallel(n_jobs=args.jobs)(
            joblib.delayed(excerpt_steps)(w, args.runs) for w in wavs
        )
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in args.runs:
        excerpts = [e for split in args.split.split(",") for e in cached(split, run)]
        model = read_model(run / "model.joblib")
        embedding = model.embedder.config
        setting: dict[str, str | float] = {
            "method": embedding.method,
            "window_s": embedding.window_s,
            "step_s": embedding.step_s,
        }
        rows += score_rows(excerpts, model, setting)
        print(f"{embedding.method} ({run.name}) done", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "eval-excerpts.csv", index=False)
    pooled = pool(results)
    baseline = one_speaker_confusion(
        [e for split in args.split.split(",") for e in cached(split, args.runs[0])]
    )
    pooled["one_speaker_confusion"] = pooled["channel"].map(baseline)
    pooled.to_csv(RESULTS_DIR / "eval.csv", index=False)
    print(pooled.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
