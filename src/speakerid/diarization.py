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

from collections.abc import Sequence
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

from speakerid.embedding import unit_rows
from speakerid.protocol import (
    ClusteringConfig,
    Embedder,
    EmbeddingConfig,
    EnrolledSpeaker,
    Mode,
    Span,
    Step,
    StreamingMode,
)

# Upper bound for the eigengap search of spectral clustering.
SPECTRAL_MAX_SPEAKERS = 8


class OnlineClusterer:
    def __init__(self, config: ClusteringConfig, embedder: Embedder) -> None:
        self.config = config
        self._similarity = embedder.similarity
        self._sums: list[NDArray[np.float64]] = []
        self._counts: list[int] = []
        # Speakers merged into another one are inactive; their indices are
        # never reused, so labels already returned keep their meaning.
        self._active: list[int] = []
        self._pending: list[NDArray[np.float64]] = []
        self._current: int | None = None

    def centroids(self) -> tuple[list[int], NDArray[np.float64]]:
        """The active speakers and their centroids."""
        return list(self._active), self._centroids(self._active)

    def update(self, step: Step) -> list[int | None]:
        """The label settled by this step, its own: a speaker index, or None
        in silence."""
        return [self._assign(step)]

    def finish(self) -> list[int | None]:
        """No step is still waiting for its label."""
        return []

    def _centroids(self, speakers: list[int]) -> NDArray[np.float64]:
        return np.array([self._sums[k] / self._counts[k] for k in speakers])

    def _assign(self, step: Step) -> int | None:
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


def as_delayed(config: ClusteringConfig) -> ClusteringConfig:
    """The online clusterer's settings tuned for the delayed mode."""
    return replace(
        config,
        online_threshold=config.delayed_threshold,
        confirm_steps=config.delayed_confirm_steps,
        merge_speakers=config.delayed_merge_speakers,
        enrolled_threshold=config.delayed_enrolled_threshold,
    )


def centre_shift(config: EmbeddingConfig) -> int:
    """How many steps ahead the window centred on a step ends."""
    return round((config.window_s - config.step_s) / (2 * config.step_s))


class DelayedClusterer:
    """The online clusterer with the delayed mode's settings, and every step
    labelled ``delay_s`` later: by the speaker whose centroid by then is most
    similar to the window centred on the step. Later centroids have seen more
    of each voice, and the centred window holds less of the previous speaker
    after a change. The online decisions themselves are not shown."""

    def __init__(self, config: ClusteringConfig, embedder: Embedder) -> None:
        self.config = as_delayed(config)
        self._online = OnlineClusterer(self.config, embedder)
        self._similarity = embedder.similarity
        self._delay = round(config.delay_s / embedder.config.step_s)
        # The centred window must have arrived by the time a step is labelled.
        self._shift = min(centre_shift(embedder.config), self._delay)
        self._steps: list[Step] = []
        self._n_labelled = 0
        self._previous: int | None = None

    def centroids(self) -> tuple[list[int], NDArray[np.float64]]:
        """The active speakers and their centroids."""
        return self._online.centroids()

    def update(self, step: Step) -> list[int | None]:
        """Labels of the steps settled by this one (at most one)."""
        self._steps.append(step)
        self._online.update(step)
        return self._settle(len(self._steps) - self._delay)

    def finish(self) -> list[int | None]:
        """Labels of the steps still waiting, from the final centroids."""
        return self._settle(len(self._steps))

    def _settle(self, end: int) -> list[int | None]:
        speakers, centroids = self.centroids()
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


type StreamingClusterer = OnlineClusterer | DelayedClusterer


def streaming_clusterer(
    mode: StreamingMode, config: ClusteringConfig, embedder: Embedder
) -> StreamingClusterer:
    """The clusterer of the online or the delayed mode."""
    if mode == "online":
        return OnlineClusterer(config, embedder)
    return DelayedClusterer(config, embedder)


def cluster(
    mode: Mode, steps: Sequence[Step], config: ClusteringConfig, embedder: Embedder
) -> list[int | None]:
    """Speaker index of every step of a recording, None in silence."""
    if mode == "spectral":
        return cluster_spectral(steps, config, embedder)
    clusterer = streaming_clusterer(mode, config, embedder)
    labels = [label for step in steps for label in clusterer.update(step)]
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
    steps: Sequence[Step], config: ClusteringConfig, embedder: Embedder
) -> list[int | None]:
    """Clusters all embedded steps at once from their pairwise similarities and
    labels each speech step from the window centred on it."""
    embedded = [i for i, s in enumerate(steps) if s.embedding is not None]
    clusters = [0] * len(embedded)
    if len(embedded) >= 2:
        embeddings = np.array([steps[i].embedding for i in embedded])
        scores = embedder.similarity(embeddings, embeddings)
        clusters = _spectral(scores, config.spectral_threshold).tolist()
    by_step = dict(zip(embedded, clusters, strict=True))
    shift = centre_shift(embedder.config)
    labels: list[int | None] = []
    previous: int | None = None
    for i, step in enumerate(steps):
        if step.speech:
            # Speech steps without an embedding take the previous speaker.
            previous = by_step.get(i + shift, by_step.get(i, previous))
        labels.append(previous if step.speech else None)
    return _first_appearance_order(labels)


def _first_appearance_order(labels: list[int | None]) -> list[int | None]:
    order: dict[int, int] = {}
    for label in labels:
        if label is not None and label not in order:
            order[label] = len(order)
    return [None if label is None else order[label] for label in labels]


# --- naming enrolled speakers -------------------------------------------------


def enrolled_names(
    clusterer: StreamingClusterer, enrolled: Sequence[EnrolledSpeaker]
) -> dict[int, int]:
    """Online speaker -> enrolled index. Each enrolled speaker names at most
    one online speaker, the one whose centroid resembles its enrolment most
    (one to one), if their cosine similarity reaches ``enrolled_threshold``.
    Centroids average many steps, so the naming firms up as a speaker keeps
    talking. Cosine rather than PLDA: PLDA scores of averages are not
    calibrated like those of single windows."""
    threshold = clusterer.config.enrolled_threshold
    speakers, centroids = clusterer.centroids()
    if threshold is None or not speakers or not enrolled:
        return {}
    enrolment = np.array([e.embedding_sum / e.n_steps for e in enrolled])
    scores = unit_rows(centroids) @ unit_rows(enrolment).T
    rows, columns = linear_sum_assignment(scores, maximize=True)
    return {
        speakers[r]: int(c)
        for r, c in zip(rows, columns, strict=True)
        if scores[r, c] >= threshold
    }


def shown_names(
    mode: StreamingMode,
    steps: Sequence[Step],
    config: ClusteringConfig,
    embedder: Embedder,
    enrolled: Sequence[EnrolledSpeaker],
) -> list[int | None]:
    """Per step, the enrolled index whose name is shown when the step is
    labelled; None in silence and for unnamed speakers."""
    clusterer = streaming_clusterer(mode, config, embedder)
    if clusterer.config.enrolled_threshold is None:
        msg = f"the model has no naming threshold for the {mode} mode"
        raise ValueError(msg)
    shown: list[int | None] = []

    def show(labels: list[int | None]) -> None:
        names = enrolled_names(clusterer, enrolled)
        shown.extend(None if label is None else names.get(label) for label in labels)

    for step in steps:
        show(clusterer.update(step))
    show(clusterer.finish())
    return shown


# --- timeline -----------------------------------------------------------------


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
