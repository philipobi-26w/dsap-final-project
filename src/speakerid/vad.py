"""Voiced-frame selection by short-time energy, zero-crossing rate and pitch."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from speakerid.features import FrameFeatures


@dataclass(frozen=True)
class VadConfig:
    # MATLAB's absolute energy threshold (0.005) depends on its signal scaling
    # and frame length, so the threshold is a quantile of the training frames.
    energy_quantile: float = 0.25
    # ZCR is crossings per sample, independent of scale, so 0.2 carries over.
    max_zcr: float = 0.2


@dataclass(frozen=True)
class VadThresholds:
    min_energy: float
    max_zcr: float
    # Stands in for missing pitch when a file has no voiced frames at all.
    fallback_pitch: float


def _energy_zcr_mask(
    frames: FrameFeatures, *, min_energy: float, max_zcr: float
) -> NDArray[np.bool_]:
    return (frames.energy > min_energy) & (frames.zcr < max_zcr)


def voiced_mask(frames: FrameFeatures, thresholds: VadThresholds) -> NDArray[np.bool_]:
    passes = _energy_zcr_mask(
        frames, min_energy=thresholds.min_energy, max_zcr=thresholds.max_zcr
    )
    # pYIN marks unvoiced frames with NaN pitch; they cannot be stacked.
    return passes & np.isfinite(frames.pitch)


def fit_vad(train_frames: Sequence[FrameFeatures], config: VadConfig) -> VadThresholds:
    energy = np.concatenate([f.energy for f in train_frames])
    min_energy = float(np.quantile(energy, config.energy_quantile))
    voiced_pitch = np.concatenate(
        [
            f.pitch[_energy_zcr_mask(f, min_energy=min_energy, max_zcr=config.max_zcr)]
            for f in train_frames
        ]
    )
    voiced_pitch = voiced_pitch[np.isfinite(voiced_pitch)]
    if voiced_pitch.size == 0:
        msg = "no voiced frames in the training data; check the VAD config"
        raise ValueError(msg)
    return VadThresholds(
        min_energy=min_energy,
        max_zcr=config.max_zcr,
        fallback_pitch=float(np.median(voiced_pitch)),
    )


def stack_features(
    frames: FrameFeatures, mask: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """MFCC + pitch of the masked frames as an (n, n_mfcc + 1) matrix."""
    return np.column_stack([frames.mfcc[mask], frames.pitch[mask]])


def select_voiced(
    frames: FrameFeatures, thresholds: VadThresholds
) -> NDArray[np.float64]:
    """Stack MFCC + pitch of the voiced frames into an (n, n_mfcc + 1) matrix."""
    mask = voiced_mask(frames, thresholds)
    if mask.any():
        return stack_features(frames, mask)
    # Fallback: keep every frame so the file still gets a prediction.
    pitch = np.where(np.isfinite(frames.pitch), frames.pitch, thresholds.fallback_pitch)
    return np.column_stack([frames.mfcc, pitch])
