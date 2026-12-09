"""Who is who: assign the step embeddings to speakers that were never enrolled.

- ``online``: leader-follower clustering, one step at a time, as the live demo
  runs it. A step joins the most similar speaker, or opens a new one once
  ``confirm_steps`` consecutive steps resemble no known speaker.
- ``offline``: agglomerative clustering of all steps after the session ends,
  each label taken from the window centred on its step instead of the window
  that ends there, i.e. with look-ahead.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import AgglomerativeClustering

from speakerid.protocol import ClusteringConfig, Span, Step


class OnlineClusterer:
    def __init__(self, config: ClusteringConfig) -> None:
        self.config = config
        self._sums: list[NDArray[np.float64]] = []
        self._pending: list[NDArray[np.float64]] = []
        self._current: int | None = None

    @property
    def n_speakers(self) -> int:
        return len(self._sums)

    def update(self, step: Step) -> int | None:
        """Speaker index of the step, or None in silence."""
        if not step.speech:
            return None
        embedding = step.embedding
        if embedding is None:
            # Speech with too few voiced frames to embed: keep the speaker.
            return self._current
        if not self._sums:
            return self._open([embedding])
        centroids = np.array(self._sums)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        similarity = centroids @ embedding
        best = int(np.argmax(similarity))
        if similarity[best] >= self.config.online_threshold:
            self._pending.clear()
            self._sums[best] = self._sums[best] + embedding
            self._current = best
            return best
        self._pending.append(embedding)
        if len(self._pending) >= self.config.confirm_steps:
            return self._open(self._pending)
        # Not confirmed yet: keep the current speaker instead of flickering.
        return self._current

    def _open(self, embeddings: list[NDArray[np.float64]]) -> int:
        self._sums.append(np.sum(embeddings, axis=0))
        self._pending = []
        self._current = len(self._sums) - 1
        return self._current


def cluster_online(steps: Sequence[Step], config: ClusteringConfig) -> list[int | None]:
    clusterer = OnlineClusterer(config)
    return [clusterer.update(step) for step in steps]


def cluster_offline(
    steps: Sequence[Step], config: ClusteringConfig, *, centre_shift: int
) -> list[int | None]:
    """``centre_shift`` is how many steps ahead the window centred on a step
    ends, i.e. round((window - step) / (2 step))."""
    embedded = [i for i, s in enumerate(steps) if s.embedding is not None]
    clusters = [0] * len(embedded)
    if len(embedded) >= 2:
        clusters = (
            AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=1.0 - config.offline_threshold,
            )
            .fit_predict(np.array([steps[i].embedding for i in embedded]))
            .tolist()
        )
    by_step = dict(zip(embedded, clusters, strict=True))
    labels: list[int | None] = [None] * len(steps)
    previous: int | None = None
    for i, step in enumerate(steps):
        if step.speech:
            # Speech steps without an embedding take the previous speaker.
            labels[i] = by_step.get(i + centre_shift, by_step.get(i, previous))
            previous = labels[i]
    return _first_appearance_order(labels)


def _first_appearance_order(labels: list[int | None]) -> list[int | None]:
    order: dict[int, int] = {}
    for label in labels:
        if label is not None and label not in order:
            order[label] = len(order)
    return [None if label is None else order[label] for label in labels]


def speaker_name(label: int) -> str:
    return f"Speaker {label + 1}"


def to_spans(
    steps: Sequence[Step],
    labels: Sequence[int | None],
    names: dict[int, str] | None = None,
) -> list[Span]:
    """Merge consecutive steps of one speaker; silence ends a span."""
    names = names or {}
    spans: list[Span] = []
    open_label: int | None = None
    for step, label in zip(steps, labels, strict=True):
        if label is not None and label == open_label and spans:
            spans[-1] = Span(spans[-1].start_s, step.end_s, spans[-1].speaker)
        elif label is not None:
            name = names.get(label, speaker_name(label))
            spans.append(Span(step.start_s, step.end_s, name))
        open_label = label
    return spans


def speaker_stats(spans: Sequence[Span]) -> pd.DataFrame:
    """Talk time, share of all speech and number of turns per speaker. A turn
    ends when someone else speaks, not at a pause."""
    speakers = [s.speaker for s in spans]
    table = pd.DataFrame(
        {
            "speaker": speakers,
            "seconds": [s.end_s - s.start_s for s in spans],
            "new_turn": [
                i == 0 or speakers[i - 1] != speaker
                for i, speaker in enumerate(speakers)
            ],
        }
    )
    stats = table.groupby("speaker", sort=False).agg(
        seconds=("seconds", "sum"), turns=("new_turn", "sum")
    )
    stats["share"] = stats["seconds"] / max(float(stats["seconds"].sum()), 1e-9)
    return stats.reset_index()
