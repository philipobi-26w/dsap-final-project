"""Speech frames from the pretrained Silero VAD (the default) or from energy
above an adaptive noise floor, and voiced frames (pitched and not
noise-like)."""

from collections import deque
from typing import TYPE_CHECKING

import librosa
import numpy as np
from numpy.typing import NDArray

from speakerid.features import CHUNK_FRAMES
from speakerid.protocol import FeatureConfig, FrameFeatures, VadConfig, VadMasks

if TYPE_CHECKING:
    import torch

# Digital silence would give -inf dB; clamp it to a level no microphone reaches.
SILENCE_DB = -120.0


def energy_db(frames: FrameFeatures) -> NDArray[np.float64]:
    return np.maximum(10 * np.log10(frames.energy + 1e-30), SILENCE_DB)


class Vad:
    """Streaming VAD. MathWorks uses a fixed energy threshold, which depends on
    the recording level; here the threshold sits ``margin_db`` above a running
    noise floor (a low quantile of the recent frame energies)."""

    def __init__(self, config: VadConfig, features: FeatureConfig) -> None:
        self.config = config
        self._history: deque[float] = deque(
            maxlen=max(1, round(config.history_s / features.hop_s))
        )
        self._n_seen = 0
        self._threshold = SILENCE_DB

    def masks(self, frames: FrameFeatures) -> VadMasks:
        level = energy_db(frames)
        # The floor is updated once per feature chunk on the global frame grid,
        # so the mask does not depend on how many frames arrive per call.
        threshold = np.empty_like(level)
        for i, value in enumerate(level):
            self._history.append(float(value))
            if self._n_seen % CHUNK_FRAMES == 0:
                history = np.fromiter(self._history, float)
                self._threshold = (
                    float(np.quantile(history, self.config.floor_quantile))
                    + self.config.margin_db
                )
            self._n_seen += 1
            threshold[i] = self._threshold
        return VadMasks(speech=level > threshold, voiced=voiced(frames, self.config))


# Silero's hysteresis: speech starts at a probability of 0.5 and ends below
# 0.35 (experiments/vad.py measured the VAD with these).
SILERO_SPEECH_ON = 0.5
SILERO_SPEECH_OFF = 0.35

# One Silero model per worker process, loaded on first use (torch is imported
# lazily, as in embedding.fit_plda). Streams run one at a time in a process —
# the live session, or one recording per joblib worker — and each SileroVad
# resets the model's recurrent state when its stream starts.
_silero_models: list[torch.jit.ScriptModule] = []


def _silero_model() -> torch.jit.ScriptModule:
    if not _silero_models:
        import torch
        from silero_vad import load_silero_vad

        torch.set_num_threads(1)
        _silero_models.append(load_silero_vad())
    return _silero_models[0]


class SileroVad:
    """Streaming Silero VAD: audio samples in, a speech decision per frame out.

    Silero decides on 32 ms chunks of audio with recurrent state; a frame
    takes the decision of the chunk holding its centre. Chunks are cut on the
    global sample grid, so the decisions are the same however the audio
    arrives in blocks. This is a pretrained neural network — the one such
    model in the pipeline, adopted because it beats the energy VAD by a wide
    margin on noisy audio (data/experiments/vad); speech confidence stays
    causal, chunk by chunk."""

    def __init__(self, config: VadConfig, features: FeatureConfig) -> None:
        if features.sample_rate == 16_000:
            chunk = 512
        elif features.sample_rate == 8_000:
            chunk = 256
        else:
            msg = f"the Silero VAD runs at 8 or 16 kHz, not {features.sample_rate}"
            raise ValueError(msg)
        self._config = config
        self._features = features
        self._chunk = chunk
        self._model: torch.jit.ScriptModule | None = None
        self._buffer = np.empty(0, dtype=np.float32)
        self._decisions: list[bool] = []
        self._speaking = False
        self._frame = 0

    def push_audio(self, samples: NDArray[np.float32]) -> None:
        """Feed audio; every completed chunk is decided at once."""
        if self._model is None:
            self._model = _silero_model()
            self._model.reset_states()

        self._buffer = np.concatenate(
            [self._buffer, samples.astype(np.float32, copy=False)]
        )
        while len(self._buffer) >= self._chunk:
            self._decide(self._buffer[: self._chunk])
            self._buffer = self._buffer[self._chunk :]

    def finish(self) -> None:
        """Decide the last, partial chunk (zero-padded), so that every frame
        of the stream gets a decision. Call at the end of the audio, before
        masking the final frames."""
        if len(self._buffer):
            chunk = np.zeros(self._chunk, dtype=np.float32)
            chunk[: len(self._buffer)] = self._buffer
            self._buffer = np.empty(0, dtype=np.float32)
            self._decide(chunk)

    def masks(self, frames: FrameFeatures) -> VadMasks:
        """The speech and voiced masks of the next ``frames.n_frames`` frames."""
        if frames.n_frames:
            centres = (
                self._frame + np.arange(frames.n_frames)
            ) * self._features.hop_length
            chunk_of = centres // self._chunk
            if chunk_of[-1] >= len(self._decisions):
                msg = (
                    "Silero has not decided the chunk of the last frame yet: "
                    "push the audio it came from first (and finish() at the "
                    "end of the stream)"
                )
                raise RuntimeError(msg)
            speech = np.asarray(self._decisions, dtype=bool)[chunk_of]
        else:
            speech = np.empty(0, dtype=bool)
        self._frame += frames.n_frames
        return VadMasks(speech=speech, voiced=voiced(frames, self._config) & speech)

    def _decide(self, chunk: NDArray[np.float32]) -> None:
        import torch

        model = self._model
        if model is None:  # finish() on a stream nobody pushed audio to
            model = _silero_model()
            model.reset_states()
            self._model = model
        with torch.no_grad():
            probability = float(
                model(
                    torch.from_numpy(np.ascontiguousarray(chunk)),
                    self._features.sample_rate,
                )
            )
        threshold = SILERO_SPEECH_OFF if self._speaking else SILERO_SPEECH_ON
        self._speaking = probability >= threshold
        self._decisions.append(self._speaking)


def voiced(frames: FrameFeatures, config: VadConfig) -> NDArray[np.bool_]:
    # No energy condition: a trimmed training file has no silence to estimate a
    # floor from, and pitched frames are well above the noise anyway. pYIN marks
    # unvoiced frames with NaN pitch; they cannot be stacked.
    pitched = np.isfinite(frames.pitch)
    if config.max_zcr is None:
        return pitched
    return (frames.zcr < config.max_zcr) & pitched


def stack_features(
    frames: FrameFeatures, mask: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """The masked frames as an (n, n_cepstra + 3) matrix: MFCCs and deltas,
    pitch in semitones (voice differences are roughly ratios, so semitones
    instead of MathWorks' Hz), its delta and the voicing probability."""
    return np.column_stack(
        [
            frames.mfcc[mask],
            librosa.hz_to_midi(frames.pitch[mask]),
            frames.pitch_delta[mask],
            frames.voicing[mask],
        ]
    )
