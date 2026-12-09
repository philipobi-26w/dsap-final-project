"""Diarization error rate (DER) on the 10 ms frame grid, without a collar."""

from collections.abc import Sequence
from functools import reduce

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from speakerid.protocol import DiarizationScores, Step


def frame_labels(
    steps: Sequence[Step], labels: Sequence[int | None], n_frames: int, hop_s: float
) -> NDArray[np.int_]:
    """Predicted speaker index of every frame, -1 where nobody speaks."""
    predicted = np.full(n_frames, -1, dtype=np.int_)
    for step, label in zip(steps, labels, strict=True):
        if label is not None:
            predicted[round(step.start_s / hop_s) : round(step.end_s / hop_s)] = label
    return predicted


def score_diarization(
    true: NDArray[np.str_], predicted: NDArray[np.int_]
) -> DiarizationScores:
    """Predicted speakers carry arbitrary indices, so each is first mapped to
    the true speaker it overlaps most, one to one (Hungarian algorithm)."""
    is_speech = true != ""
    is_predicted = predicted >= 0
    both = is_speech & is_predicted
    speakers, true_index = np.unique(true[both], return_inverse=True)
    clusters, cluster_index = np.unique(predicted[both], return_inverse=True)
    overlap = np.zeros((len(speakers), len(clusters)), dtype=np.int_)
    np.add.at(overlap, (true_index, cluster_index), 1)
    rows, columns = linear_sum_assignment(overlap, maximize=True)
    correct = int(overlap[rows, columns].sum())
    return DiarizationScores(
        speech=int(is_speech.sum()),
        missed=int((is_speech & ~is_predicted).sum()),
        false_alarm=int((~is_speech & is_predicted).sum()),
        confusion=int(both.sum()) - correct,
        true_speakers=len(np.unique(true[is_speech])),
        predicted_speakers=len(np.unique(predicted[is_predicted])),
    )


def total(scores: Sequence[DiarizationScores]) -> DiarizationScores:
    """Pooled frame counts for the DER. Speaker counts are summed as well, so
    take the speaker-count error from the per-conversation scores."""
    return reduce(
        lambda a, b: DiarizationScores(
            speech=a.speech + b.speech,
            missed=a.missed + b.missed,
            false_alarm=a.false_alarm + b.false_alarm,
            confusion=a.confusion + b.confusion,
            true_speakers=a.true_speakers + b.true_speakers,
            predicted_speakers=a.predicted_speakers + b.predicted_speakers,
        ),
        scores,
    )
