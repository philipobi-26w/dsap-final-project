"""Per-frame MFCC, pitch, zero-crossing rate and short-time energy."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import joblib
import librosa
import numpy as np
from numpy.typing import NDArray
from scipy.signal import get_window

from speakerid.data import Utterance, load_audio

# MATLAB's pitch() search range.
PITCH_FMIN_HZ = 50.0
PITCH_FMAX_HZ = 400.0


@dataclass(frozen=True)
class FeatureConfig:
    # 16 kHz and a 10 ms hop instead of MathWorks' 48 kHz / 5 ms: speech energy
    # sits well below 8 kHz, and a quarter of the frames keeps KNN tractable.
    sample_rate: int = 16_000
    frame_length_s: float = 0.030
    hop_s: float = 0.010
    n_mfcc: int = 13

    @property
    def frame_length(self) -> int:
        return round(self.frame_length_s * self.sample_rate)

    @property
    def hop_length(self) -> int:
        return round(self.hop_s * self.sample_rate)


@dataclass(frozen=True)
class FrameFeatures:
    mfcc: NDArray[np.float64]  # (n_frames, n_mfcc)
    pitch: NDArray[np.float64]  # (n_frames,), NaN on unvoiced frames
    zcr: NDArray[np.float64]  # (n_frames,), crossings per sample
    energy: NDArray[np.float64]  # (n_frames,), sum of squared windowed samples

    @property
    def n_frames(self) -> int:
        return len(self.pitch)


@dataclass(frozen=True)
class FileFeatures:
    utterance: Utterance
    frames: FrameFeatures


def _pitch_frame_length(sample_rate: int) -> int:
    # YIN needs at least two periods of the lowest pitch, more than 30 ms at 50 Hz,
    # so pitch uses a longer window centred on the same frame positions.
    min_length = 2 * math.ceil(sample_rate / PITCH_FMIN_HZ) + 2
    return 2 ** math.ceil(math.log2(min_length))


def extract_features(
    signal: NDArray[np.float32], config: FeatureConfig
) -> FrameFeatures:
    n, hop = config.frame_length, config.hop_length
    window = get_window("hamming", n, fftbins=True)

    # top_db=None gives a plain log of the mel energies, as MATLAB's mfcc does,
    # instead of clipping relative to each file's loudest frame.
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=config.sample_rate,
        n_mfcc=config.n_mfcc,
        n_fft=n,
        hop_length=hop,
        window=window,
        n_mels=32,
        top_db=None,
    ).T
    pitch, _, _ = librosa.pyin(
        signal,
        fmin=PITCH_FMIN_HZ,
        fmax=PITCH_FMAX_HZ,
        sr=config.sample_rate,
        frame_length=_pitch_frame_length(config.sample_rate),
        hop_length=hop,
    )
    zcr = librosa.feature.zero_crossing_rate(signal, frame_length=n, hop_length=hop)[0]
    # Same centred framing as librosa's stft (center=True, zero padding).
    frames = librosa.util.frame(np.pad(signal, n // 2), frame_length=n, hop_length=hop)
    energy = np.sum((frames * window[:, np.newaxis]) ** 2, axis=0)

    n_frames = min(len(mfcc), len(pitch), len(zcr), len(energy))
    return FrameFeatures(
        mfcc=mfcc[:n_frames].astype(np.float64),
        pitch=pitch[:n_frames].astype(np.float64),
        zcr=zcr[:n_frames].astype(np.float64),
        energy=energy[:n_frames].astype(np.float64),
    )


def _cache_path(cache_dir: Path, utterance: Utterance, config: FeatureConfig) -> Path:
    key = hashlib.sha1(repr(config).encode()).hexdigest()[:12]
    # The path hash keeps two corpus copies with the same file names apart.
    source = hashlib.sha1(str(utterance.path.resolve()).encode()).hexdigest()[:8]
    return cache_dir / key / utterance.speaker / f"{utterance.path.stem}-{source}.npz"


def load_frames(path: Path) -> FrameFeatures:
    with np.load(path) as stored:
        return FrameFeatures(
            mfcc=stored["mfcc"],
            pitch=stored["pitch"],
            zcr=stored["zcr"],
            energy=stored["energy"],
        )


def save_frames(path: Path, frames: FrameFeatures) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path, mfcc=frames.mfcc, pitch=frames.pitch, zcr=frames.zcr, energy=frames.energy
    )


def _extract_file(
    utterance: Utterance, config: FeatureConfig, cache_dir: Path | None
) -> FileFeatures:
    cache = None if cache_dir is None else _cache_path(cache_dir, utterance, config)
    if cache is not None and cache.is_file():
        return FileFeatures(utterance=utterance, frames=load_frames(cache))

    signal = load_audio(utterance.path, sample_rate=config.sample_rate)
    frames = extract_features(signal, config)
    if cache is not None:
        save_frames(cache, frames)
    return FileFeatures(utterance=utterance, frames=frames)


def extract_files(
    utterances: tuple[Utterance, ...],
    config: FeatureConfig,
    *,
    cache_dir: Path | None = None,
    n_jobs: int = -1,
) -> tuple[FileFeatures, ...]:
    tasks = (joblib.delayed(_extract_file)(u, config, cache_dir) for u in utterances)
    return tuple(joblib.Parallel(n_jobs=n_jobs)(tasks))
