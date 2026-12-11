"""Who is who: assign the step embeddings to speakers that were never enrolled.

- ``online``: leader-follower clustering, one step at a time, as the live demo
  runs it. A step joins the most similar speaker, or opens a new one once
  ``confirm_steps`` consecutive steps resemble no known speaker.
- ``offline``: agglomerative clustering of all steps after the session ends,
  each label taken from the window centred on its step instead of the window
  that ends there, i.e. with look-ahead.
- ``spectral``: like offline, but spectral clustering (Wang et al. 2018), which
  picks the number of speakers from the eigengap of the affinity matrix.

All three compare embeddings through the embedder's similarity: cosine, or the
PLDA log-likelihood ratio.
"""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import AgglomerativeClustering
from spectralcluster import (
    RefinementName,
    RefinementOptions,
    SpectralClusterer,
    ThresholdType,
)

from speakerid.protocol import ClusteringConfig, Similarity, Span, Step

# Upper bound for the eigengap search of spectral clustering.
SPECTRAL_MAX_SPEAKERS = 8


class OnlineClusterer:
    def __init__(self, config: ClusteringConfig, similarity: Similarity) -> None:
        self.config = config
        self._similarity = similarity
        self._sums: list[NDArray[np.float64]] = []
        self._counts: list[int] = []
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
        centroids = np.array(self._sums) / np.array(self._counts)[:, np.newaxis]
        similarity = self._similarity(embedding[np.newaxis], centroids)[0]
        best = int(np.argmax(similarity))
        if similarity[best] >= self.config.online_threshold:
            self._pending.clear()
            self._sums[best] = self._sums[best] + embedding
            self._counts[best] += 1
            self._current = best
            return best
        self._pending.append(embedding)
        if len(self._pending) >= self.config.confirm_steps:
            return self._open(self._pending)
        # Not confirmed yet: keep the current speaker instead of flickering.
        return self._current

    def _open(self, embeddings: list[NDArray[np.float64]]) -> int:
        self._sums.append(np.sum(embeddings, axis=0))
        self._counts.append(len(embeddings))
        self._pending = []
        self._current = len(self._sums) - 1
        return self._current


def cluster_online(
    steps: Sequence[Step], config: ClusteringConfig, *, similarity: Similarity
) -> list[int | None]:
    clusterer = OnlineClusterer(config, similarity)
    return [clusterer.update(step) for step in steps]


def _agglomerative(scores: NDArray[np.float64], threshold: float) -> NDArray[np.intp]:
    # Distances must be non-negative; average linkage is invariant to the shift.
    shift = max(float(scores.max()), threshold) + 1.0
    return AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=shift - threshold,
    ).fit_predict(shift - scores)


def _spectral(scores: NDArray[np.float64], p_percentile: float) -> NDArray[np.intp]:
    # Min-max scaling turns cosines and PLDA log-likelihood ratios alike into
    # the [0, 1] affinities spectral clustering expects.
    affinity = (scores - scores.min()) / max(float(np.ptp(scores)), 1e-12)
    # The refinement of the ICASSP 2018 paper (spectralcluster's configs.py).
    refinement = RefinementOptions(
        gaussian_blur_sigma=1,
        p_percentile=p_percentile,
        thresholding_soft_multiplier=0.01,
        thresholding_type=ThresholdType.RowMax,
        refinement_sequence=[
            RefinementName.CropDiagonal,
            RefinementName.GaussianBlur,
            RefinementName.RowWiseThreshold,
            RefinementName.Symmetrize,
            RefinementName.Diffuse,
            RefinementName.RowWiseNormalize,
        ],
    )
    return SpectralClusterer(
        min_clusters=1,
        max_clusters=SPECTRAL_MAX_SPEAKERS,
        refinement_options=refinement,
    ).predict_with_affinity(affinity)


def cluster_offline(
    steps: Sequence[Step],
    config: ClusteringConfig,
    *,
    similarity: Similarity,
    centre_shift: int,
) -> list[int | None]:
    """``centre_shift`` is how many steps ahead the window centred on a step
    ends, i.e. round((window - step) / (2 step))."""
    return _cluster_all(
        steps,
        lambda scores: _agglomerative(scores, config.offline_threshold),
        similarity=similarity,
        centre_shift=centre_shift,
    )


def cluster_spectral(
    steps: Sequence[Step],
    config: ClusteringConfig,
    *,
    similarity: Similarity,
    centre_shift: int,
) -> list[int | None]:
    return _cluster_all(
        steps,
        lambda scores: _spectral(scores, config.spectral_threshold),
        similarity=similarity,
        centre_shift=centre_shift,
    )


def _cluster_all(
    steps: Sequence[Step],
    cluster: Callable[[NDArray[np.float64]], NDArray[np.intp]],
    *,
    similarity: Similarity,
    centre_shift: int,
) -> list[int | None]:
    """Clusters all embedded steps at once from their pairwise similarities and
    labels each speech step from the window centred on it."""
    embedded = [i for i, s in enumerate(steps) if s.embedding is not None]
    clusters = [0] * len(embedded)
    if len(embedded) >= 2:
        embeddings = np.array([steps[i].embedding for i in embedded])
        clusters = cluster(similarity(embeddings, embeddings)).tolist()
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
