"""The streaming path shared by the live demo and the evaluation:
audio -> frame features -> voiced frames -> one embedding per step -> speakers."""

from collections import deque
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from speakerid.change import ChangeDetector
from speakerid.diarization import (
    NamingClusterer,
    OnlineClusterer,
    as_delayed,
    delayed_label,
    speaker_name,
    to_spans,
)
from speakerid.embedding import MIN_WINDOW_FRAMES, warper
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
)
from speakerid.vad import Vad, stack_features

# A step counts as speech when at least half of its frames are loud enough.
MIN_STEP_SPEECH = 0.5
# Each side of a detected speaker change holds at least this much voiced speech.
CHANGE_MIN_S = 0.3


class StepEmbedder:
    """Every ``step_s`` seconds, decides speech or silence from the step's
    frames and, in speech, embeds the voiced frames of the last ``window_s``
    seconds. The frames are first z-scored with the background
    statistics and then shifted by the running mean of the session so far,
    which removes a constant channel (another microphone or room). With
    ``change_penalty``, a detected change of speaker restarts the window at the
    change point."""

    def __init__(
        self, embedder: Embedder, *, features: FeatureConfig, vad: VadConfig
    ) -> None:
        config = embedder.config
        self._embedder = embedder
        self._vad = Vad(vad, features)
        self._hop_s = features.hop_s
        self._step = max(1, round(config.step_s / features.hop_s))
        self._window = max(self._step, round(config.window_s / features.hop_s))
        self._prior = (
            None if config.cmn_prior_s is None else config.cmn_prior_s / features.hop_s
        )
        self._warper = warper(config, features.hop_s)
        self._detector = (
            None
            if config.change_penalty is None
            else ChangeDetector(
                penalty=config.change_penalty,
                min_frames=round(CHANGE_MIN_S / features.hop_s),
            )
        )
        self._history = max(
            self._window,
            round(config.change_history_s / features.hop_s) if self._detector else 0,
        )
        # Frame index of the last detected change; earlier frames are not used.
        self._change = 0
        self._sum: NDArray[np.float64] | None = None
        self._count = 0
        self._rows: deque[tuple[int, NDArray[np.float64]]] = deque()
        # Speech flags of the frames from the start of the next step on.
        self._speech = np.empty(0, dtype=bool)
        self._n_frames = 0
        self._next_end = self._step

    def push(self, frames: FrameFeatures) -> list[Step]:
        masks = self._vad.masks(frames)
        self._speech = np.concatenate([self._speech, masks.speech])
        mask = masks.voiced
        if mask.any():
            rows = self._normalise(
                self._embedder.normalise(stack_features(frames, mask))
            )
            indices = self._n_frames + np.flatnonzero(mask)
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

    def _normalise(self, rows: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._warper is not None:
            return self._warper.warp(rows)
        if self._prior is None:
            return rows
        # Running mean with the background mean (zero after z-scoring) as a
        # prior worth cmn_prior_s seconds of speech.
        if self._sum is None:
            self._sum = np.zeros(rows.shape[1])
        cumulative = self._sum + np.cumsum(rows, axis=0)
        counts = self._count + np.arange(1, len(rows) + 1)
        self._sum = cumulative[-1]
        self._count = int(counts[-1])
        return rows - cumulative / (self._prior + counts)[:, np.newaxis]

    def _emit(self, end: int) -> Step:
        start = end - self._step
        while self._rows and self._rows[0][0] < max(end - self._history, self._change):
            self._rows.popleft()
        if self._detector is not None:
            recent = [(index, row) for index, row in self._rows if index < end]
            if recent:
                split = self._detector.change_point(np.array([r for _, r in recent]))
                if split is not None:
                    self._change = recent[split][0]
        window = [
            row
            for index, row in self._rows
            if max(end - self._window, self._change) <= index < end
        ]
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
    embedder: Embedder,
    *,
    features: FeatureConfig,
    vad: VadConfig,
) -> list[Step]:
    """Steps of a whole recording, exactly as the live stream produces them."""
    stepper = StepEmbedder(embedder, features=features, vad=vad)
    return stepper.push(frames) + stepper.flush()


class Diarizer:
    """Audio in, speaker timeline out, one block at a time. With ``delayed``,
    a step's label is settled ``clustering.delay_s`` after the step (the
    delayed mode), so ``labels`` trails ``steps`` by that much. With enrolled
    speakers, labels 0..K-1 are theirs (``NamingClusterer``)."""

    def __init__(
        self,
        model: DiarizerModel,
        *,
        delayed: bool = False,
        enrolled: Sequence[EnrolledSpeaker] = (),
    ) -> None:
        self.model = model
        self._features = StreamingFeatures(model.features)
        self._stepper = StepEmbedder(
            model.embedder, features=model.features, vad=model.vad
        )
        clustering = as_delayed(model.clustering) if delayed else model.clustering
        similarity = model.embedder.similarity
        self._clusterer = (
            NamingClusterer(clustering, similarity, enrolled)
            if enrolled
            else OnlineClusterer(clustering, similarity)
        )
        # Cleared when the labels are replaced by a re-clustering.
        self.enrolled_names = tuple(e.name for e in enrolled)
        self._delay_steps = (
            round(model.clustering.delay_s / model.embedder.config.step_s)
            if delayed
            else 0
        )
        self._decisions: list[int | None] = []
        self.steps: list[Step] = []
        self.labels: list[int | None] = []

    @property
    def elapsed_s(self) -> float:
        return self.steps[-1].end_s if self.steps else 0.0

    def push(self, samples: NDArray[np.float32]) -> None:
        self._add(self._stepper.push(self._features.push(samples)))

    def finish(self) -> None:
        self._add(self._stepper.push(self._features.flush()))
        self._add(self._stepper.flush())
        self._settle(pending=0)

    @property
    def names(self) -> dict[int, str]:
        """Display name of every label so far: enrolled speakers by name, the
        others "Speaker 1", "Speaker 2", ... in order of appearance."""
        enrolled = len(self.enrolled_names)
        others = sorted({x for x in self.labels if x is not None and x >= enrolled})
        return dict(enumerate(self.enrolled_names)) | {
            label: speaker_name(i) for i, label in enumerate(others)
        }

    def spans(self, names: dict[int, str] | None = None) -> list[Span]:
        """``names`` adds to or overrides ``self.names``."""
        return to_spans(
            self.steps[: len(self.labels)], self.labels, self.names | (names or {})
        )

    def _add(self, steps: Sequence[Step]) -> None:
        for step in steps:
            self.steps.append(step)
            self._decisions.append(self._clusterer.update(step))
        self._settle(pending=self._delay_steps)

    def _settle(self, *, pending: int) -> None:
        """Labels every step that has ``pending`` later decisions after it."""
        while len(self.labels) < len(self.steps) - pending:
            self.labels.append(
                delayed_label(
                    self.steps, self._decisions, len(self.labels), self._delay_steps
                )
            )
