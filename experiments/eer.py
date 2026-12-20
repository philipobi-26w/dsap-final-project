"""Equal error rate (EER) of same-speaker decisions on single windows: it tests
the embeddings alone, without clustering."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import roc_curve

from speakerid.embedding import file_windows
from speakerid.protocol import Embedder, Step, VoicedFrames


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
