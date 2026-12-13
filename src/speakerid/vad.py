"""Speech frames (energy above an adaptive noise floor) and voiced frames
(pitched and not noise-like)."""

from collections import deque

import librosa
import numpy as np
from numpy.typing import NDArray

from speakerid.features import CHUNK_FRAMES
from speakerid.protocol import FeatureConfig, FrameFeatures, VadConfig, VadMasks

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
