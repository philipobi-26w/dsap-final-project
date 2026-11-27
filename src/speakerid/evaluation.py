"""Frame- and file-level accuracy and confusion matrices."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix

from speakerid.data import Utterance


@dataclass(frozen=True)
class FilePrediction:
    utterance: Utterance
    predicted: str
    n_frames: int


@dataclass(frozen=True)
class Predictions:
    frame_true: NDArray[np.str_]
    frame_predicted: NDArray[np.str_]
    files: tuple[FilePrediction, ...]


@dataclass(frozen=True)
class Scores:
    frame_accuracy: float
    file_accuracy: float
    # Rows are true speakers, columns predicted speakers.
    frame_confusion: pd.DataFrame
    file_confusion: pd.DataFrame
    file_predictions: pd.DataFrame


def confusion_table(
    true: Sequence[str] | NDArray[np.str_],
    predicted: Sequence[str] | NDArray[np.str_],
    speakers: Sequence[str],
) -> pd.DataFrame:
    matrix = confusion_matrix(true, predicted, labels=list(speakers))
    return pd.DataFrame(
        matrix,
        index=pd.Index(speakers, name="true"),
        columns=pd.Index(speakers, name="predicted"),
    )


def file_table(files: Sequence[FilePrediction]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "utterance_id": [f.utterance.utterance_id for f in files],
            "speaker": [f.utterance.speaker for f in files],
            "predicted": [f.predicted for f in files],
            "shared_text": [f.utterance.shared_text for f in files],
            "n_frames": [f.n_frames for f in files],
        }
    )


def score(predictions: Predictions, speakers: Sequence[str]) -> Scores:
    files = file_table(predictions.files)
    return Scores(
        frame_accuracy=float(
            accuracy_score(predictions.frame_true, predictions.frame_predicted)
        ),
        file_accuracy=float(accuracy_score(files["speaker"], files["predicted"])),
        frame_confusion=confusion_table(
            predictions.frame_true, predictions.frame_predicted, speakers
        ),
        file_confusion=confusion_table(files["speaker"], files["predicted"], speakers),
        file_predictions=files,
    )


def fold_table(folds: Sequence[Scores]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame_accuracy": [s.frame_accuracy for s in folds],
            "file_accuracy": [s.file_accuracy for s in folds],
        },
        index=pd.RangeIndex(1, len(folds) + 1, name="fold"),
    )
