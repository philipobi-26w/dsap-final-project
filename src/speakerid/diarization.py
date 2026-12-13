"""Who is who: assign the step embeddings to speakers, and name the enrolled ones.

- ``online``: leader-follower clustering, one step at a time, as the live demo
  runs it. A step joins the most similar speaker, or opens a new one once
  ``confirm_steps`` consecutive steps resemble no known speaker; two speakers
  whose centroids become similar are merged.
- ``delayed``: the online clusterer runs as above, but each step is labelled
  ``delay_s`` later, by the speaker whose centroid by then is most similar to
  the window centred on the step: a fixed latency, and fewer late switches.
- ``spectral``: spectral clustering (Wang et al. 2018) of all steps after the
  session ends, which picks the number of speakers from the eigengap of the
  affinity matrix. Each label is taken from the window centred on its step
  instead of the window that ends there, i.e. with look-ahead.

All modes compare embeddings through the embedder's similarity: cosine, or the
PLDA log-likelihood ratio.

Enrolled speakers do not change the clustering. ``enrolled_names`` names the
online speakers whose centroids resemble an enrolment closely enough; a name
belongs to a speaker, so it is shown for all of that speaker's steps.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from spectralcluster import (
    RefinementName,
    RefinementOptions,
    SpectralClusterer,
    ThresholdType,
)

from speakerid.protocol import (
    ClusteringConfig,
    EmbeddingConfig,
    EnrolledSpeaker,
    Similarity,
    Span,
    Step,
)

# Upper bound for the eigengap search of spectral clustering.
SPECTRAL_MAX_SPEAKERS = 8


class OnlineClusterer:
    def __init__(self, config: ClusteringConfig, similarity: Similarity) -> None:
        self.config = config
        self._similarity = similarity
        self._sums: list[NDArray[np.float64]] = []
        self._counts: list[int] = []
        # Speakers merged into another one are inactive; their indices are
        # never reused, so labels already returned keep their meaning.
        self._active: list[int] = []
        self._pending: list[NDArray[np.float64]] = []
        self._current: int | None = None

    @property
    def n_speakers(self) -> int:
        return len(self._active)

    def centroids(self) -> tuple[list[int], NDArray[np.float64]]:
        """The active speakers and their centroids."""
        return list(self._active), self._centroids(self._active)

    def _centroids(self, speakers: list[int]) -> NDArray[np.float64]:
        return np.array([self._sums[k] / self._counts[k] for k in speakers])

    def update(self, step: Step) -> int | None:
        """Speaker index of the step, or None in silence."""
        if not step.speech:
            return None
        embedding = step.embedding
        if embedding is None:
            # Speech with too few voiced frames to embed: keep the speaker.
            return self._current
        if not self._active:
            return self._open([embedding])
        similarity = self._similarity(
            embedding[np.newaxis], self._centroids(self._active)
        )[0]
        best = self._active[int(np.argmax(similarity))]
        if similarity.max() >= self.config.online_threshold:
            self._pending.clear()
            self._sums[best] = self._sums[best] + embedding
            self._counts[best] += 1
            self._current = (
                self._merge_into_similar(best) if self.config.merge_speakers else best
            )
            return self._current
        self._pending.append(embedding)
        if len(self._pending) >= self.config.confirm_steps:
            return self._open(self._pending)
        # Not confirmed yet: keep the current speaker instead of flickering.
        return self._current

    def _open(self, embeddings: list[NDArray[np.float64]]) -> int:
        self._sums.append(np.sum(embeddings, axis=0))
        self._counts.append(len(embeddings))
        self._active.append(len(self._sums) - 1)
        self._pending = []
        self._current = len(self._sums) - 1
        return self._current

    def _merge_into_similar(self, speaker: int) -> int:
        """Merges the speaker with the most similar other one if their
        centroids reach the threshold (a split speaker caught up), keeping the
        lower index; returns the surviving index."""
        others = [k for k in self._active if k != speaker]
        if not others:
            return speaker
        similarity = self._similarity(
            self._centroids([speaker]), self._centroids(others)
        )[0]
        if similarity.max() < self.config.online_threshold:
            return speaker
        keep, drop = sorted((speaker, others[int(np.argmax(similarity))]))
        self._sums[keep] = self._sums[keep] + self._sums[drop]
        self._counts[keep] += self._counts[drop]
        self._active.remove(drop)
        return keep


def _unit_rows(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def enrolment_centroids(enrolled: Sequence[EnrolledSpeaker]) -> NDArray[np.float64]:
    return np.array([e.embedding_sum / e.n_steps for e in enrolled])


def enrolled_names(
    clusterer: OnlineClusterer, enrolment: NDArray[np.float64], threshold: float
) -> dict[int, int]:
    """Online speaker -> enrolled index. Each enrolled speaker names at most
    one online speaker, the one whose centroid resembles its enrolment most
    (one to one), if their cosine similarity reaches ``threshold``. Centroids
    average many steps, so the naming firms up as a speaker keeps talking.
    Cosine rather than PLDA: PLDA scores of averages are not calibrated like
    those of single windows."""
    speakers, centroids = clusterer.centroids()
    if not speakers or not len(enrolment):
        return {}
    scores = _unit_rows(centroids) @ _unit_rows(enrolment).T
    rows, columns = linear_sum_assignment(scores, maximize=True)
    return {
        speakers[r]: int(c)
        for r, c in zip(rows, columns, strict=True)
        if scores[r, c] >= threshold
    }


def centre_shift(config: EmbeddingConfig) -> int:
    """How many steps ahead the window centred on a step ends."""
    return round((config.window_s - config.step_s) / (2 * config.step_s))


class DelayedClusterer:
    """The online clusterer, with every step labelled ``delay_steps`` steps
    later: by the speaker whose centroid by then is most similar to the
    window centred on the step. Later centroids have seen more of each voice,
    and the centred window holds less of the previous speaker after a change.
    The online decisions themselves are not shown."""

    def __init__(
        self,
        config: ClusteringConfig,
        similarity: Similarity,
        *,
        delay_steps: int,
        centre_shift: int,
    ) -> None:
        self.online = OnlineClusterer(config, similarity)
        self._similarity = similarity
        self._delay = delay_steps
        # The centred window must have arrived by the time a step is labelled.
        self._shift = min(centre_shift, delay_steps)
        self._steps: list[Step] = []
        self._n_labelled = 0
        self._previous: int | None = None

    def update(self, step: Step) -> list[int | None]:
        """Labels of the steps settled by this one (at most one)."""
        self._steps.append(step)
        self.online.update(step)
        return self._settle(len(self._steps) - self._delay)

    def finish(self) -> list[int | None]:
        """Labels of the steps still waiting, from the final centroids."""
        return self._settle(len(self._steps))

    def _settle(self, end: int) -> list[int | None]:
        speakers, centroids = self.online.centroids()
        labels = []
        while self._n_labelled < end:
            labels.append(self._label(self._n_labelled, speakers, centroids))
            self._n_labelled += 1
        return labels

    def _label(
        self, i: int, speakers: list[int], centroids: NDArray[np.float64]
    ) -> int | None:
        if not self._steps[i].speech:
            return None
        centred = min(i + self._shift, len(self._steps) - 1)
        embedding = self._steps[centred].embedding
        if embedding is not None and speakers:
            scores = self._similarity(embedding[np.newaxis], centroids)[0]
            self._previous = speakers[int(np.argmax(scores))]
        # Without an embedding, the speech step keeps the previous speaker.
        return self._previous


def name_online(
    steps: Sequence[Step],
    config: ClusteringConfig,
    *,
    similarity: Similarity,
    enrolled: Sequence[EnrolledSpeaker],
    delay: tuple[int, int] | None = None,
) -> list[tuple[int, int | None] | None]:
    """Per step, the speaker and the enrolled index shown for it when it is
    labelled (None while unnamed); None in silence. ``delay`` is
    (delay_steps, centre_shift) for the delayed mode."""
    threshold = config.enrolled_threshold
    if threshold is None:
        msg = "naming enrolled speakers needs ClusteringConfig.enrolled_threshold"
        raise ValueError(msg)
    enrolment = enrolment_centroids(enrolled)
    named: list[tuple[int, int | None] | None] = []

    def show(clusterer: OnlineClusterer, labels: Sequence[int | None]) -> None:
        names = enrolled_names(clusterer, enrolment, threshold)
        named.extend(None if x is None else (x, names.get(x)) for x in labels)

    if delay is None:
        online = OnlineClusterer(config, similarity)
        for step in steps:
            show(online, [online.update(step)])
        return named
    delayed = DelayedClusterer(
        config, similarity, delay_steps=delay[0], centre_shift=delay[1]
    )
    for step in steps:
        show(delayed.online, delayed.update(step))
    show(delayed.online, delayed.finish())
    return named


def cluster_online(
    steps: Sequence[Step], config: ClusteringConfig, *, similarity: Similarity
) -> list[int | None]:
    clusterer = OnlineClusterer(config, similarity)
    return [clusterer.update(step) for step in steps]


def as_delayed(config: ClusteringConfig) -> ClusteringConfig:
    """The online clusterer's settings tuned for the delayed mode."""
    return replace(
        config,
        online_threshold=config.delayed_threshold,
        confirm_steps=config.delayed_confirm_steps,
        merge_speakers=config.delayed_merge_speakers,
        enrolled_threshold=config.delayed_enrolled_threshold,
    )


def cluster_delayed(
    steps: Sequence[Step],
    config: ClusteringConfig,
    *,
    similarity: Similarity,
    embedding: EmbeddingConfig,
) -> list[int | None]:
    clusterer = DelayedClusterer(
        as_delayed(config),
        similarity,
        delay_steps=round(config.delay_s / embedding.step_s),
        centre_shift=centre_shift(embedding),
    )
    labels = []
    for step in steps:
        labels += clusterer.update(step)
    return labels + clusterer.finish()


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


def cluster_spectral(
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
