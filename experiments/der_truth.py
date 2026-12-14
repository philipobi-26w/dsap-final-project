"""Why did the DERs jump after the truth stopped counting file-edge silence?

The same trained models, steps and predicted labels are scored twice: against
the current trimmed truth and against the old truth that called every whole
VCTK file speech. False alarms are also split into the trimmed edges of files
and the pauses between utterances, for both the energy VAD's speech mask and
the final predicted labels.
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from speakerid.conversations import speech_span
from speakerid.data import split_speakers
from speakerid.evaluation import frame_labels, score_diarization, total
from speakerid.protocol import (
    MODES,
    DiarizationScores,
    DiarizerModel,
    ExperimentConfig,
    Recordings,
)
from speakerid.testing import clusterer, embed_recordings, load_recordings
from speakerid.vad import Vad


def old_truth(recordings: Recordings, hop_s: float) -> tuple[NDArray[np.str_], ...]:
    """The pre-trim truth: a whole file is speech, edge silence included."""
    out = []
    for conversation, frames in zip(
        recordings.conversations, recordings.frames, strict=True
    ):
        centres = np.arange(frames.n_frames) * hop_s
        width = max(len(s.utterance.speaker) for s in conversation.segments)
        truth = np.full(frames.n_frames, "", dtype=f"<U{width}")
        for segment in conversation.segments:
            inside = (centres >= segment.start_s) & (centres < segment.end_s)
            truth[inside] = segment.utterance.speaker
        out.append(truth)
    return tuple(out)


def categories(
    recordings: Recordings, hop_s: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Per recording: in a trimmed file edge, or in a pause between files."""
    edges: list[NDArray[np.bool_]] = []
    pauses: list[NDArray[np.bool_]] = []
    for conversation, frames in zip(
        recordings.conversations, recordings.frames, strict=True
    ):
        centres = np.arange(frames.n_frames) * hop_s
        edge = np.zeros(frames.n_frames, dtype=bool)
        pause = np.ones(frames.n_frames, dtype=bool)
        for segment in conversation.segments:
            first, last = speech_span(segment.utterance.path)
            pause &= ~((centres >= segment.start_s) & (centres < segment.end_s))
            edge |= (centres >= segment.start_s) & (centres < segment.start_s + first)
            edge |= (centres >= segment.start_s + last) & (centres < segment.end_s)
        edges.append(edge)
        pauses.append(pause)
    return tuple(edges), tuple(pauses)


def score_row(scores: list[DiarizationScores]) -> dict[str, float]:
    pooled = total(scores)
    return {
        "der": pooled.der,
        "missed": pooled.missed / pooled.speech,
        "false_alarm": pooled.false_alarm / pooled.speech,
        "confusion": pooled.confusion / pooled.speech,
        "speaker_count_error": float(
            np.mean([abs(s.predicted_speakers - s.true_speakers) for s in scores])
        ),
        "speech_frames": float(pooled.speech),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=Path("data/runs/container-check")
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/experiments/der-truth")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, DiarizerModel] = {
        "online": joblib.load(args.model_dir / "model.joblib"),
        "delayed": joblib.load(args.model_dir / "model-delayed.joblib"),
    }
    # The saved container-check models predate the slim EmbeddingModel: they
    # carry the fitted LDA instead of its projection matrix.
    for model in models.values():
        embedder = model.embedder
        if not hasattr(embedder, "projection"):
            lda = getattr(embedder, "lda", None)
            embedder.projection = (  # type: ignore[attr-defined]
                None
                if lda is None
                else lda.scalings_[:, : len(lda.explained_variance_ratio_)]
            )
    probe = models["online"]
    config = replace(
        ExperimentConfig(),
        features=probe.features,
        vad=probe.vad,
        cache_dir=args.cache_dir,
    )
    groups = split_speakers(config.data)
    print("loading eval recordings", flush=True)
    recordings = load_recordings(groups.eval, config)
    hop_s = config.features.hop_s
    trimmed = recordings.truth
    full = old_truth(recordings, hop_s)
    edges, pauses = categories(recordings, hop_s)

    rows: list[dict[str, float | str]] = []
    category_rows: list[dict[str, float | str]] = []
    vad_rows: list[dict[str, float | str]] = []

    for frames, new, edge, pause in zip(
        recordings.frames, trimmed, edges, pauses, strict=True
    ):
        masks = Vad(probe.vad, probe.features).masks(frames)
        for name, mask in (("edge", edge), ("pause", pause)):
            frames_n = int(mask.sum())
            vad_rows.append(
                {
                    "category": name,
                    "frames": float(frames_n),
                    "vad_speech": float((masks.speech & mask).sum()),
                    "vad_speech_share": float((masks.speech & mask).sum() / frames_n),
                    "truth_speech_frames": float(((new != "") & mask).sum()),
                }
            )

    vad_table = (
        pd.DataFrame(vad_rows)
        .groupby("category", as_index=False)
        .sum(numeric_only=True)
    )
    vad_table["vad_speech_share"] = vad_table["vad_speech"] / vad_table["frames"]
    vad_table.to_csv(args.output_dir / "vad_categories.csv", index=False)
    print(vad_table.to_string(index=False), flush=True)

    for model_name, model in models.items():
        print(
            f"embedding eval with {model_name} model "
            f"({model.embedder.config.method}, {model.embedder.config.window_s} s)",
            flush=True,
        )
        started = time.time()
        steps = embed_recordings(
            recordings, model.embedder, features=model.features, vad=model.vad
        )
        print(f"  steps after {time.time() - started:.0f} s", flush=True)
        setting = {
            "model": model_name,
            "method": model.embedder.config.method,
            "window_s": model.embedder.config.window_s,
        }
        for mode in MODES:
            cluster = clusterer(mode, model.embedder)
            predicted = [
                frame_labels(s, cluster(s, model.clustering), len(t), hop_s)
                for s, t in zip(steps, trimmed, strict=True)
            ]
            for truth_name, truth in (("trimmed", trimmed), ("full_file", full)):
                scores = [
                    score_diarization(t, p)
                    for t, p in zip(truth, predicted, strict=True)
                ]
                rows.append(
                    setting | {"mode": mode, "truth": truth_name} | score_row(scores)
                )
            for name, mask in (("edge", edges), ("pause", pauses)):
                false_alarms = sum(
                    int(((t == "") & (p >= 0) & m).sum())
                    for t, p, m in zip(trimmed, predicted, mask, strict=True)
                )
                category_rows.append(
                    setting
                    | {
                        "mode": mode,
                        "category": name,
                        "false_alarm_frames": float(false_alarms),
                    }
                )

    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "truth_comparison.csv", index=False)
    print(
        table.pivot_table(
            index=["model", "method", "window_s", "mode"],
            columns="truth",
            values=["der", "missed", "false_alarm", "confusion"],
        )
        .round(3)
        .to_string(),
        flush=True,
    )
    categories_table = pd.DataFrame(category_rows)
    share = categories_table.pivot_table(
        index=["model", "mode"], columns="category", values="false_alarm_frames"
    )
    share["edge_share"] = share["edge"] / (share["edge"] + share["pause"])
    share.to_csv(args.output_dir / "false_alarm_categories.csv")
    print(share.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
