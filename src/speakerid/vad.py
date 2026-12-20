"""Speech frames from the pretrained Silero VAD, and voiced frames (speech,
pitched and not noise-like)."""

from functools import cache
from typing import TYPE_CHECKING

import librosa
import numpy as np
from numpy.typing import NDArray

from speakerid.protocol import FeatureConfig, FrameFeatures, VadConfig, VadMasks

if TYPE_CHECKING:
    import torch

# Samples Silero decides on at once, per sample rate it supports (32 ms).
SILERO_CHUNK = {16_000: 512, 8_000: 256}


@cache
def _silero_model() -> torch.jit.ScriptModule:
    """One model per process. Its recurrent state is shared, so streams run one
    at a time, and each SileroVad resets the state when its stream starts."""
    # Imported here: torch is slow to import, and not every stage needs it.
    import torch
    from silero_vad import load_silero_vad

    torch.set_num_threads(1)
    return load_silero_vad()


class SileroVad:
    """Streaming Silero VAD: audio samples in, a speech decision per frame out.

    Silero decides on 32 ms chunks of audio with recurrent state; a frame
    takes the decision of the chunk holding its centre. Chunks are cut on the
    global sample grid, so the decisions are causal and the same however the
    audio arrives in blocks. This is the one pretrained neural network in the
    pipeline, adopted because it beats an energy threshold by a wide margin on
    noisy audio (data/experiments/vad)."""

    def __init__(self, config: VadConfig, features: FeatureConfig) -> None:
        if features.sample_rate not in SILERO_CHUNK:
            msg = f"the Silero VAD runs at 8 or 16 kHz, not {features.sample_rate}"
            raise ValueError(msg)
        self._config = config
        self._features = features
        self._chunk = SILERO_CHUNK[features.sample_rate]
        self._model: torch.jit.ScriptModule | None = None
        self._buffer = np.empty(0, dtype=np.float32)
        self._decisions: list[bool] = []
        self._speaking = False
        self._n_frames = 0

    def push_audio(self, samples: NDArray[np.float32]) -> None:
        """Feed audio; every completed chunk is decided at once."""
        self._buffer = np.concatenate(
            [self._buffer, samples.astype(np.float32, copy=False)]
        )
        while len(self._buffer) >= self._chunk:
            self._decide(self._buffer[: self._chunk])
            self._buffer = self._buffer[self._chunk :]

    def finish(self) -> None:
        """Decide the last, partial chunk (zero-padded), so that every frame
        of the stream gets a decision. Call at the end of the audio, before
        masking the final frames. With no partial chunk left a silent one is
        decided anyway: the last frame is centred on the audio's end sample,
        which lies in the chunk after a whole number of chunks."""
        chunk = np.zeros(self._chunk, dtype=np.float32)
        chunk[: len(self._buffer)] = self._buffer
        self._buffer = np.empty(0, dtype=np.float32)
        self._decide(chunk)

    def masks(self, frames: FrameFeatures) -> VadMasks:
        """The speech and voiced masks of the next ``frames.n_frames`` frames,
        whose audio must have been pushed before."""
        index = self._n_frames + np.arange(frames.n_frames)
        self._n_frames += frames.n_frames
        chunk_of = index * self._features.hop_length // self._chunk
        speech = np.array(self._decisions, dtype=bool)[chunk_of]
        return VadMasks(speech=speech, voiced=voiced(frames, self._config) & speech)

    def _decide(self, chunk: NDArray[np.float32]) -> None:
        import torch

        if self._model is None:
            self._model = _silero_model()
            self._model.reset_states()
        with torch.no_grad():
            probability = float(
                self._model(
                    torch.from_numpy(np.ascontiguousarray(chunk)),
                    self._features.sample_rate,
                )
            )
        threshold = (
            self._config.speech_off if self._speaking else self._config.speech_on
        )
        self._speaking = probability >= threshold
        self._decisions.append(self._speaking)


def voiced(frames: FrameFeatures, config: VadConfig) -> NDArray[np.bool_]:
    """Pitched and not noise-like. Enough to select the frames of a background
    file, which holds speech only; a stream also asks for Silero speech."""
    # pYIN marks unvoiced frames with NaN pitch.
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
