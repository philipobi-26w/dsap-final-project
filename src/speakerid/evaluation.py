"""Diarization error rate (DER) on the 10 ms frame grid, without a collar, how
well enrolled speakers are named, and the equal error rate (EER) of
same-speaker decisions on single windows."""

from collections.abc import Sequence
from functools import reduce

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_curve

from speakerid.embedding import file_windows
from speakerid.protocol import (
    DiarizationScores,
    Embedder,
    EnrolmentScores,
    Step,
    VoicedFrames,
)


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


def score_enrolment(
    true: NDArray[np.str_], shown: NDArray[np.int_], enrolled: Sequence[str]
) -> EnrolmentScores:
    """``shown`` is the enrolled index whose name each frame showed at its
    time (-1: no name). Names have a fixed meaning, so they are scored as
    they are, without the DER's mapping."""
    is_speech = true != ""
    is_enrolled = np.isin(true, list(enrolled)) & is_speech
    as_enrolled = shown >= 0
    names = np.array([*enrolled, ""])
    named = names[np.where(as_enrolled, shown, len(enrolled))]
    return EnrolmentScores(
        enrolled_speech=int(is_enrolled.sum()),
        enrolled_correct=int((is_enrolled & (named == true)).sum()),
        unknown_speech=int((is_speech & ~is_enrolled).sum()),
        unknown_as_enrolled=int((is_speech & ~is_enrolled & as_enrolled).sum()),
    )


def total_enrolment(scores: Sequence[EnrolmentScores]) -> EnrolmentScores:
    return EnrolmentScores(
        enrolled_speech=sum(s.enrolled_speech for s in scores),
        enrolled_correct=sum(s.enrolled_correct for s in scores),
        unknown_speech=sum(s.unknown_speech for s in scores),
        unknown_as_enrolled=sum(s.unknown_as_enrolled for s in scores),
    )


def equal_error_rate(scores: NDArray[np.float64], same: NDArray[np.bool_]) -> float:
    """Where false acceptance and false rejection of same-speaker pairs meet."""
    fpr, tpr, _ = roc_curve(same, scores)
    fnr = 1 - tpr
    i = np.argmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def window_eer(
    embedder: Embedder, files: Sequence[VoicedFrames], *, window_frames: int
) -> tuple[float, int]:
    """EER of all pairs of single-speaker windows cut from the files
    (``file_windows``) except pairs from the same file, and the number of
    windows."""
    vectors, speakers, sources = [], [], []
    for i, file in enumerate(files):
        if len(file.features) == 0:
            continue
        rows = embedder.normalise(file.features)
        for window in file_windows(file, rows, window_frames=window_frames):
            vectors.append(embedder.embed(window))
            speakers.append(file.speaker)
            sources.append(i)
    embeddings = np.array(vectors)
    speaker, source = np.array(speakers), np.array(sources)
    scores = embedder.similarity(embeddings, embeddings)
    keep = np.triu(np.ones_like(scores, dtype=bool), k=1) & (
        source[:, None] != source[None, :]
    )
    same = (speaker[:, None] == speaker[None, :])[keep]
    return equal_error_rate(scores[keep], same), len(embeddings)


def _turns(truth: NDArray[np.str_]) -> NDArray[np.int_]:
    """Per frame, the index of its run of one speaker's talk, pauses ignored
    (-1 in pauses)."""
    speech = np.flatnonzero(truth != "")
    turn = np.full(len(truth), -1)
    if len(speech):
        labels = truth[speech]
        turn[speech] = np.concatenate([[0], np.cumsum(labels[1:] != labels[:-1])])
    return turn


def conversation_eer(
    recordings: Sequence[tuple[Sequence[Step], NDArray[np.str_]]],
    embedder: Embedder,
    *,
    hop_s: float,
) -> tuple[float, int]:
    """EER of the step embeddings whose window holds one speaker's talk only,
    taken without overlap, over pairs within each recording (the same room and
    microphone) from different turns; and the number of windows."""
    window = round(embedder.config.window_s / hop_s)
    scores, same, n_windows = [], [], 0
    for steps, truth in recordings:
        turns = _turns(truth)
        vectors, speakers, turn_ids = [], [], []
        next_free = 0
        for step in steps:
            end = round(step.end_s / hop_s)
            start = end - window
            if step.embedding is None or start < next_free or start < 0:
                continue
            talk = truth[start:end][truth[start:end] != ""]
            ids = set(turns[start:end][turns[start:end] >= 0].tolist())
            if len(talk) == 0 or len(set(talk.tolist())) > 1 or len(ids) > 1:
                continue
            vectors.append(step.embedding)
            speakers.append(str(talk[0]))
            turn_ids.append(ids.pop())
            next_free = end
        if len(vectors) < 2:
            continue
        n_windows += len(vectors)
        embeddings = np.array(vectors)
        speaker, turn = np.array(speakers), np.array(turn_ids)
        pairs = embedder.similarity(embeddings, embeddings)
        keep = np.triu(np.ones_like(pairs, dtype=bool), k=1) & (
            turn[:, None] != turn[None, :]
        )
        scores.append(pairs[keep])
        same.append((speaker[:, None] == speaker[None, :])[keep])
    return equal_error_rate(np.concatenate(scores), np.concatenate(same)), n_windows
