"""Frame-, file- and turn-level accuracy and confusion matrices."""

from collections import Counter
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


@dataclass(frozen=True)
class ConversationPrediction:
    """Decoded labels for the voiced frames of one conversation."""

    conversation_id: str
    true: NDArray[np.str_]  # "" where the frame lies in a pause
    predicted: NDArray[np.str_]
    turn: NDArray[np.int_]  # -1 where the frame lies in a pause


@dataclass(frozen=True)
class SegmentationScores:
    # Over voiced frames that lie inside a turn.
    frame_accuracy: float
    # A turn counts as correct when most of its frames carry its speaker.
    turn_accuracy: float
    # Predicted speaker changes per true change; 1 means no fragmentation.
    change_ratio: float
    frame_confusion: pd.DataFrame


def _majority(labels: NDArray[np.str_]) -> str:
    counts = Counter(labels.tolist())
    # Sorted first, so ties go to the earliest speaker ID.
    return max(sorted(counts), key=counts.__getitem__)


def _turn_hits(prediction: ConversationPrediction) -> list[bool]:
    return [
        _majority(prediction.predicted[prediction.turn == turn])
        == prediction.true[prediction.turn == turn][0]
        for turn in np.unique(prediction.turn[prediction.turn >= 0])
    ]


def _n_changes(labels: NDArray[np.str_]) -> int:
    return int(np.count_nonzero(labels[1:] != labels[:-1]))


def score_segmentation(
    predictions: Sequence[ConversationPrediction], speakers: Sequence[str]
) -> SegmentationScores:
    true = np.concatenate([p.true for p in predictions])
    predicted = np.concatenate([p.predicted for p in predictions])
    in_turn = true != ""
    turn_hits = [hit for p in predictions for hit in _turn_hits(p)]
    true_changes = sum(_n_changes(p.true[p.true != ""]) for p in predictions)
    predicted_changes = sum(_n_changes(p.predicted) for p in predictions)
    return SegmentationScores(
        frame_accuracy=float(accuracy_score(true[in_turn], predicted[in_turn])),
        turn_accuracy=float(np.mean(turn_hits)),
        change_ratio=predicted_changes / max(true_changes, 1),
        frame_confusion=confusion_table(true[in_turn], predicted[in_turn], speakers),
    )
