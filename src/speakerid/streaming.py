"""The streaming path shared by the live demo and the evaluation:
audio -> frame features -> voiced frames -> one embedding per step -> speakers."""

from collections import deque
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from speakerid.diarization import (
    DelayedClusterer,
    OnlineClusterer,
    as_delayed,
    centre_shift,
    enrolled_names,
    enrolment_centroids,
    speaker_name,
    to_spans,
)
from speakerid.embedding import MIN_WINDOW_FRAMES
from speakerid.features import StreamingFeatures
from speakerid.protocol import (
    DiarizerModel,
    Embedder,
    EnrolledSpeaker,
    FeatureConfig,
    FrameFeatures,
    Span,
    Step,
    VadConfig,
    VadMasks,
)
from speakerid.vad import SileroVad, stack_features

# A step counts as speech when at least half of its frames are speech.
MIN_STEP_SPEECH = 0.5


class StepEmbedder:
    """Every ``step_s`` seconds, decides speech or silence from the step's
    frames and, in speech, embeds the voiced frames of the last ``window_s``
    seconds, z-scored with the background statistics."""

    def __init__(self, embedder: Embedder, *, hop_s: float) -> None:
        config = embedder.config
        self._embedder = embedder
        self._hop_s = hop_s
        self._step = max(1, round(config.step_s / hop_s))
        self._window = max(self._step, round(config.window_s / hop_s))
        self._rows: deque[tuple[int, NDArray[np.float64]]] = deque()
        # Speech flags of the frames from the start of the next step on.
        self._speech = np.empty(0, dtype=bool)
        self._n_frames = 0
        self._next_end = self._step

    def push(self, frames: FrameFeatures, masks: VadMasks) -> list[Step]:
        self._speech = np.concatenate([self._speech, masks.speech])
        if masks.voiced.any():
            rows = self._embedder.normalise(stack_features(frames, masks.voiced))
            indices = self._n_frames + np.flatnonzero(masks.voiced)
            self._rows.extend(zip(indices.tolist(), rows, strict=True))
        self._n_frames += frames.n_frames
        steps = []
        while self._next_end <= self._n_frames:
            steps.append(self._emit(self._next_end))
            self._next_end += self._step
        return steps

    def flush(self) -> list[Step]:
        """The last, partial step."""
        if self._next_end - self._step >= self._n_frames:
            return []
        return [self._emit(self._n_frames)]

    def _emit(self, end: int) -> Step:
        start = end - self._step
        while self._rows and self._rows[0][0] < end - self._window:
            self._rows.popleft()
        window = [row for index, row in self._rows if index < end]
        is_speech = bool(self._speech[: end - start].mean() >= MIN_STEP_SPEECH)
        self._speech = self._speech[end - start :]
        embedding = (
            self._embedder.embed(np.array(window))
            if is_speech and len(window) >= MIN_WINDOW_FRAMES
            else None
        )
        return Step(start * self._hop_s, end * self._hop_s, is_speech, embedding)


def embed_steps(
    frames: FrameFeatures,
    audio: NDArray[np.float32],
    embedder: Embedder,
    *,
    features: FeatureConfig,
    vad: VadConfig,
) -> list[Step]:
    """Steps of a whole recording, exactly as the live stream produces them,
    from its ``audio`` (for the VAD) and the ``frames`` extracted from it."""
    silero = SileroVad(vad, features)
    silero.push_audio(audio)
    silero.finish()
    stepper = StepEmbedder(embedder, hop_s=features.hop_s)
    return stepper.push(frames, silero.masks(frames)) + stepper.flush()


class Diarizer:
    """Audio in, speaker timeline out, one block at a time. With ``delay_s``
    (the delayed mode), a step's label is settled that long after the step, so
    ``labels`` trails ``steps`` by that much. Enrolled speakers are recognised
    by name (``names``)."""

    def __init__(
        self,
        model: DiarizerModel,
        *,
        delay_s: float | None = None,
        enrolled: Sequence[EnrolledSpeaker] = (),
    ) -> None:
        self.model = model
        self._features = StreamingFeatures(model.features)
        self._vad = SileroVad(model.vad, model.features)
        self._stepper = StepEmbedder(model.embedder, hop_s=model.features.hop_s)
        similarity = model.embedder.similarity
        clustering = model.clustering
        self._delayed: DelayedClusterer | None = None
        if delay_s is None:
            self._clusterer = OnlineClusterer(clustering, similarity)
        else:
            clustering = as_delayed(clustering)
            embedding = model.embedder.config
            self._delayed = DelayedClusterer(
                clustering,
                similarity,
                delay_steps=round(delay_s / embedding.step_s),
                centre_shift=centre_shift(embedding),
            )
            self._clusterer = self._delayed.online
        self._naming_threshold = clustering.enrolled_threshold
        # Cleared when the labels are replaced by a re-clustering.
        self.enrolled = tuple(enrolled)
        self.steps: list[Step] = []
        self.labels: list[int | None] = []

    @property
    def elapsed_s(self) -> float:
        return self.steps[-1].end_s if self.steps else 0.0

    def push(self, samples: NDArray[np.float32]) -> None:
        self._vad.push_audio(samples)
        self._embed(self._features.push(samples))

    def finish(self) -> None:
        self._vad.finish()
        self._embed(self._features.flush())
        self._add(self._stepper.flush())
        if self._delayed is not None:
            self.labels += self._delayed.finish()

    def named(self) -> dict[int, str]:
        """The speakers currently recognised as enrolled ones, by name."""
        if not self.enrolled or self._naming_threshold is None:
            return {}
        names = enrolled_names(
            self._clusterer,
            enrolment_centroids(self.enrolled),
            self._naming_threshold,
        )
        return {label: self.enrolled[i].name for label, i in names.items()}

    @property
    def names(self) -> dict[int, str]:
        """Display name of every label so far: enrolled speakers by name, the
        others "Speaker 1", "Speaker 2", ... in order of appearance. A name
        belongs to a speaker, so it applies to all of the speaker's steps."""
        named = self.named()
        others = [
            label
            for label in dict.fromkeys(x for x in self.labels if x is not None)
            if label not in named
        ]
        return named | {label: speaker_name(i) for i, label in enumerate(others)}

    def spans(self, names: dict[int, str] | None = None) -> list[Span]:
        """``names`` adds to or overrides ``self.names``."""
        return to_spans(
            self.steps[: len(self.labels)], self.labels, self.names | (names or {})
        )

    def _embed(self, frames: FrameFeatures) -> None:
        self._add(self._stepper.push(frames, self._vad.masks(frames)))

    def _add(self, steps: Sequence[Step]) -> None:
        for step in steps:
            self.steps.append(step)
            if self._delayed is None:
                self.labels.append(self._clusterer.update(step))
            else:
                self.labels += self._delayed.update(step)
