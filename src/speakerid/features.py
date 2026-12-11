"""Per-frame MFCCs with deltas, pitch, voicing, zero-crossing rate and
short-time energy, for whole files (pretraining) and as a causal stream (live
audio and conversations)."""

import hashlib
import math
from dataclasses import fields
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.signal import get_window

from speakerid.data import load_audio
from speakerid.protocol import FeatureConfig, FrameFeatures, Utterance

# MATLAB's pitch() search range.
PITCH_FMIN_HZ = 50.0
PITCH_FMAX_HZ = 400.0
# librosa's default delta width: a delta at frame t uses frames t-4 .. t+4.
DELTA_WIDTH = 9
# Part of the cache keys: bump it when the extraction code changes.
FEATURE_VERSION = 2


def _pitch_frame_length(sample_rate: int) -> int:
    # YIN needs at least two periods of the lowest pitch, more than 30 ms at 50 Hz,
    # so pitch uses a longer window centred on the same frame positions.
    min_length = 2 * math.ceil(sample_rate / PITCH_FMIN_HZ) + 2
    return 2 ** math.ceil(math.log2(min_length))


def _with_deltas(mfcc: NDArray[np.float64], order: int) -> NDArray[np.float64]:
    """(n_mfcc, n_frames) -> (n_frames, n_mfcc * (order + 1))."""
    deltas = [
        librosa.feature.delta(mfcc, width=DELTA_WIDTH, order=k, mode="nearest")
        for k in range(1, order + 1)
    ]
    return np.concatenate([mfcc, *deltas]).T


def _pitch_delta(pitch_hz: NDArray[np.float64]) -> NDArray[np.float64]:
    """Delta of the pitch in semitones, finite on every frame: the unvoiced
    gaps are bridged by linear interpolation first."""
    semitones = pd.Series(librosa.hz_to_midi(pitch_hz))
    bridged = semitones.interpolate(limit_direction="both").fillna(0.0).to_numpy()
    return librosa.feature.delta(bridged, width=DELTA_WIDTH, mode="nearest")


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
        n_mels=config.n_mels,
        top_db=None,
    )
    pitch, _, voicing = librosa.pyin(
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

    n_frames = min(mfcc.shape[1], len(pitch), len(zcr), len(energy))
    pitch = pitch[:n_frames].astype(np.float64)
    return FrameFeatures(
        mfcc=_with_deltas(mfcc[:, :n_frames].astype(np.float64), config.delta_order),
        pitch=pitch,
        pitch_delta=_pitch_delta(pitch),
        voicing=voicing[:n_frames].astype(np.float64),
        zcr=zcr[:n_frames].astype(np.float64),
        energy=energy[:n_frames].astype(np.float64),
    )


def _cache_path(cache_dir: Path, utterance: Utterance, config: FeatureConfig) -> Path:
    key = hashlib.sha1(f"stream v{FEATURE_VERSION} {config!r}".encode()).hexdigest()[
        :12
    ]
    # The path hash keeps two corpus copies with the same file names apart.
    source = hashlib.sha1(str(utterance.path.resolve()).encode()).hexdigest()[:8]
    return cache_dir / key / utterance.speaker / f"{utterance.path.stem}-{source}.npz"


_FIELDS = tuple(f.name for f in fields(FrameFeatures))


def load_frames(path: Path) -> FrameFeatures:
    with np.load(path) as stored:
        return FrameFeatures(**{name: stored[name] for name in _FIELDS})


def save_frames(path: Path, frames: FrameFeatures) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{name: getattr(frames, name) for name in _FIELDS})


def _extract_file(
    utterance: Utterance, config: FeatureConfig, cache_dir: Path | None
) -> FrameFeatures:
    cache = None if cache_dir is None else _cache_path(cache_dir, utterance, config)
    if cache is not None and cache.is_file():
        return load_frames(cache)

    # Pretraining frames go through the same causal chunks as the live stream:
    # pYIN's voicing differs slightly between chunks and whole files.
    frames = stream_features(load_audio(utterance.path, config.sample_rate), config)
    if cache is not None:
        save_frames(cache, frames)
    return frames


def extract_files(
    utterances: tuple[Utterance, ...],
    config: FeatureConfig,
    *,
    cache_dir: Path | None = None,
    n_jobs: int = -1,
) -> tuple[FrameFeatures, ...]:
    tasks = (joblib.delayed(_extract_file)(u, config, cache_dir) for u in utterances)
    return tuple(joblib.Parallel(n_jobs=n_jobs)(tasks))


def empty_frames(config: FeatureConfig) -> FrameFeatures:
    empty = {name: np.empty(0) for name in _FIELDS}
    return FrameFeatures(**empty | {"mfcc": np.empty((0, config.n_cepstra))})


def concat_frames(parts: list[FrameFeatures], config: FeatureConfig) -> FrameFeatures:
    if not parts:
        return empty_frames(config)
    return FrameFeatures(
        **{name: np.concatenate([getattr(p, name) for p in parts]) for name in _FIELDS}
    )


def _slice_frames(frames: FrameFeatures, start: int, stop: int) -> FrameFeatures:
    return FrameFeatures(
        **{name: getattr(frames, name)[start:stop] for name in _FIELDS}
    )


# Frames are emitted in fixed chunks on a global grid, so the output does not
# depend on how the audio arrives (mic blocks, or a whole file at once).
CHUNK_FRAMES = 10
# Audio before a chunk that pYIN's Viterbi pass and the windows may look at.
LEFT_CONTEXT_S = 0.25


class StreamingFeatures:
    """Causal feature extraction: a frame is emitted once the audio of the
    frames its deltas use has arrived, including pYIN's window of the last of
    them, i.e. with about 70 ms of look-ahead."""

    def __init__(self, config: FeatureConfig) -> None:
        self.config = config
        hop = config.hop_length
        self._context = math.ceil(LEFT_CONTEXT_S * config.sample_rate / hop) * hop
        self._lookahead = (
            _pitch_frame_length(config.sample_rate) // 2 + DELTA_WIDTH // 2 * hop
        )
        self._audio = np.empty(0, dtype=np.float32)
        self._audio_start = 0  # global index of self._audio[0]
        self._n_samples = 0
        self._next_frame = 0

    def push(self, samples: NDArray[np.float32]) -> FrameFeatures:
        self._audio = np.concatenate([self._audio, samples.astype(np.float32)])
        self._n_samples += len(samples)
        hop = self.config.hop_length
        parts = []
        while (
            self._next_frame + CHUNK_FRAMES - 1
        ) * hop + self._lookahead < self._n_samples:
            stop_sample = (self._next_frame + CHUNK_FRAMES - 1) * hop + self._lookahead
            parts.append(self._emit(self._next_frame + CHUNK_FRAMES, stop_sample))
        return concat_frames(parts, self.config)

    def flush(self) -> FrameFeatures:
        """The remaining frames, zero-padded at the end like a whole file."""
        n_total = 1 + self._n_samples // self.config.hop_length
        if self._next_frame >= n_total:
            return empty_frames(self.config)
        return self._emit(n_total, self._n_samples)

    def _emit(self, stop_frame: int, stop_sample: int) -> FrameFeatures:
        hop = self.config.hop_length
        start_sample = max(0, self._next_frame * hop - self._context)
        chunk = self._audio[
            start_sample - self._audio_start : stop_sample - self._audio_start
        ]
        frames = extract_features(chunk, self.config)
        first = self._next_frame - start_sample // hop
        emitted = _slice_frames(frames, first, first + stop_frame - self._next_frame)
        self._next_frame = stop_frame
        keep_from = max(0, self._next_frame * hop - self._context)
        self._audio = self._audio[keep_from - self._audio_start :]
        self._audio_start = keep_from
        return emitted


def stream_features(
    signal: NDArray[np.float32], config: FeatureConfig
) -> FrameFeatures:
    """Features of a whole signal, computed exactly as the live stream does."""
    stream = StreamingFeatures(config)
    return concat_frames([stream.push(signal), stream.flush()], config)
