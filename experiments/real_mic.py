"""How do the saved models do on a real microphone recording?

Streams a WAV through each saved model exactly as the live demo does and
scores it against hand labels exported from Audacity (File > Export > Labels:
``start<TAB>end<TAB>speaker`` per line, the label text is the speaker's name).
Reports the DER with its parts and the number of speakers found for every
mode, and, if enrolment recordings exist, how often an enrolled speaker's
speech carries their name (identification) and how often anyone else's does
(false acceptance). Speakers are enrolled by folder name, so label them with
the names used for ``scripts/enrol.py``.

``--thresholds`` reruns the online and delayed clustering with each given
similarity threshold instead of the tuned one (what ``live.py --threshold``
sets), to see where speakers stop being merged or split on real audio.
"""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from speakerid.data import load_audio
from speakerid.diarization import as_delayed
from speakerid.enrolment import load_enrolled
from speakerid.evaluation import frame_labels, score_diarization, score_enrolment
from speakerid.features import stream_features
from speakerid.protocol import MODES, DiarizerModel, Step
from speakerid.streaming import embed_steps
from speakerid.testing import NAMING_MODES, _shown, clusterer
from speakerid.training import load_model

RESULTS_DIR = Path("data/experiments/real-mic")
# Each run's live model; its model-delayed.joblib is the same model, and
# every mode is scored with each. "plda" and "augmented" are the plda 1.5 s
# models (the first AMI runs), "ubm" the ubm 1.5 s demo model.
MODELS = {
    "ubm": Path("data/runs/ubm"),
    "plda": Path("data/runs/default-plda"),
    "augmented": Path("data/runs/augmented"),
}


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


def score_model(
    recording: str,
    name: str,
    model: DiarizerModel,
    audio: NDArray[np.float32],
    labels: pd.DataFrame,
    enrolled_run: Path,
    thresholds: Sequence[float] = (),
) -> list[dict[str, object]]:
    """One row per mode with the tuned thresholds, then one per online /
    delayed mode and threshold in ``thresholds``."""
    frames = stream_features(audio, model.features)
    steps: list[Step] = embed_steps(
        frames, model.embedder, features=model.features, vad=model.vad, audio=audio
    )
    hop_s = model.features.hop_s
    truth, overlap = label_truth(labels, frames.n_frames, hop_s)
    scored = ~overlap
    setup: dict[str, object] = {
        "recording": recording,
        "model": name,
        "method": model.embedder.config.method,
        "window_s": model.embedder.config.window_s,
        "speech_s": float((truth != "").sum() * hop_s),
        "nonspeech_s": float((truth == "").sum() * hop_s),
        "overlap_s": float(overlap.sum() * hop_s),
    }
    enrolled = load_enrolled(enrolled_run, model)
    names = [s.name for s in enrolled]
    settings = [(model.clustering, MODES)]
    settings += [
        (
            replace(model.clustering, online_threshold=t, delayed_threshold=t),
            NAMING_MODES,
        )
        for t in thresholds
    ]
    rows = []
    for clustering, modes in settings:
        for mode in modes:
            predicted = frame_labels(
                steps,
                clusterer(mode, model.embedder)(steps, clustering),
                len(truth),
                hop_s,
            )
            scores = score_diarization(truth[scored], predicted[scored])
            row = setup | {
                "mode": mode,
                "threshold": (
                    clustering.online_threshold
                    if mode == "online"
                    else clustering.delayed_threshold
                ),
                "tuned_threshold": clustering == model.clustering,
                "der": scores.der,
                "missed": scores.missed / scores.speech,
                "false_alarm": scores.false_alarm / scores.speech,
                "confusion": scores.confusion / scores.speech,
                "false_alarm_s": scores.false_alarm * hop_s,
                "true_speakers": scores.true_speakers,
                "predicted_speakers": scores.predicted_speakers,
                "speaker_count_error": abs(
                    scores.predicted_speakers - scores.true_speakers
                ),
                # Frame counts, to pool recordings frame-weighted.
                "speech_frames": scores.speech,
                "missed_frames": scores.missed,
                "false_alarm_frames": scores.false_alarm,
                "confusion_frames": scores.confusion,
            }
            if enrolled and mode in NAMING_MODES:
                shown = _shown(steps, mode, clustering, model.embedder, enrolled)
                named = score_enrolment(
                    truth[scored],
                    frame_labels(steps, shown, len(truth), hop_s)[scored],
                    names,
                )
                naming = clustering if mode == "online" else as_delayed(clustering)
                row |= {
                    "enrolled": " ".join(names),
                    "enrolled_threshold": naming.enrolled_threshold,
                    "identification_accuracy": (
                        named.identification_accuracy
                        if named.enrolled_speech
                        else np.nan
                    ),
                    "false_acceptance": (
                        named.false_acceptance if named.unknown_speech else np.nan
                    ),
                    "enrolled_frames": named.enrolled_speech,
                    "enrolled_correct_frames": named.enrolled_correct,
                }
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument(
        "--labels", type=Path, help="Audacity labels (default: the WAV's .txt)"
    )
    parser.add_argument(
        "--enrolled-run",
        type=Path,
        default=Path("data/runs/default"),
        help="run folder whose enrolled/ holds the enrolment recordings",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=list(MODELS)
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[],
        help="also cluster with these similarity thresholds (results: <wav>-sweep.csv)",
    )
    args = parser.parse_args()
    labels = read_labels(args.labels or args.wav.with_suffix(".txt"))

    rows = []
    for name in args.models:
        model = load_model(MODELS[name])
        audio = load_audio(args.wav, sample_rate=model.features.sample_rate)
        rows += score_model(
            args.wav.stem,
            name,
            model,
            audio,
            labels,
            args.enrolled_run,
            args.thresholds,
        )
        print(f"{name} done")

    results = pd.DataFrame(rows)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    suffix = "-sweep" if args.thresholds else ""
    path = args.results_dir / f"{args.wav.stem}{suffix}.csv"
    results.to_csv(path, index=False)
    columns = [
        "model",
        "mode",
        "threshold",
        "der",
        "missed",
        "false_alarm",
        "confusion",
    ]
    columns += ["predicted_speakers"]
    columns += [
        c for c in ("identification_accuracy", "false_acceptance") if c in results
    ]
    print(results[columns].round(3).to_string(index=False))
    print(f"saved {path}")


if __name__ == "__main__":
    # loky's worker start fails in the Claude Code sandbox (os.sysconf).
    joblib.parallel_config(backend="multiprocessing")
    main()
