"""Worse audio on purpose: a simulated room, background noise and a laptop
microphone, applied in that order (the order sound travels). Used for degraded
test conversations and for degraded copies of the background files."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import joblib
import librosa
import numpy as np
import pandas as pd
import pyroomacoustics as pra
from numpy.typing import NDArray
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

from speakerid.data import load_audio
from speakerid.features import (
    FEATURE_VERSION,
    load_frames,
    save_frames,
    stream_features,
)
from speakerid.protocol import Conversation, FeatureConfig, FrameFeatures, Utterance

# Chance of each stage in a pretraining copy (at least one is applied).
REVERB_P, NOISE_P, LAPTOP_P = 0.7, 0.8, 0.7
# Room sizes (m) and microphone height: a laptop on a table.
ROOM_MIN, ROOM_MAX = (3.0, 3.0, 2.4), (8.0, 6.0, 3.2)
MIC_HEIGHT_M = (0.7, 1.0)
TALKER_HEIGHT_M = (1.1, 1.7)
WALL_MARGIN_M = 0.3
# Laptop microphone: high-pass, low-pass and a few resonances of its housing,
# then automatic gain control with a soft limiter, then its own hiss.
LAPTOP_HIGHPASS_HZ = (150.0, 300.0)
LAPTOP_LOWPASS_HZ = (5000.0, 7500.0)
LAPTOP_PEAK_HZ = (300.0, 5000.0)
LAPTOP_PEAK_DB = 6.0
LAPTOP_RMS = 0.1
LAPTOP_LIMIT = 0.3
LAPTOP_HISS_SNR_DB = (35.0, 45.0)
# ESC-50 clips are padded with digital silence; only their sounding parts mix in.
CLIP_TOP_DB = 40.0
BABBLE_TALKERS = (3, 6)


@dataclass(frozen=True)
class Degradation:
    """The acoustic path of one recording: room, background noise, microphone."""

    # Reverberation time of a simulated shoebox room; None: no room.
    rt60_s: float | None = None
    # Distance of each talker from the microphone.
    distance_m: tuple[float, float] = (1.0, 2.5)
    # Speech-to-noise ratio of the background noise; None: no noise.
    snr_db: float | None = None
    # Band-limited, coloured, compressed and hissing, like a laptop microphone.
    laptop: bool = False


@dataclass(frozen=True)
class NoisePool:
    """Where background noise comes from; the pretraining and test pools are
    disjoint."""

    clips: tuple[Path, ...]  # environmental sounds (ESC-50)
    babble: tuple[Utterance, ...] = ()  # utterances summed into babble


@dataclass(frozen=True)
class AugmentConfig:
    """Degraded copies of the background files for pretraining, each with a
    random room, noise and microphone drawn from these ranges."""

    esc50_root: Path = Path("data/ESC-50")
    copies: int = 1
    rt60_s: tuple[float, float] = (0.2, 0.9)
    distance_m: tuple[float, float] = (0.5, 3.0)
    snr_db: tuple[float, float] = (5.0, 20.0)
    seed: int = 0


class _Talk(NamedTuple):
    talker: int
    start: int  # first sample
    audio: NDArray[np.float32]


def esc50_clips(root: Path, folds: Sequence[int]) -> tuple[Path, ...]:
    meta = pd.read_csv(root / "meta" / "esc50.csv")
    names = meta.loc[meta["fold"].isin(folds), "filename"]
    return tuple(root / "audio" / name for name in names)


def _seeded(*parts: object) -> np.random.Generator:
    digest = hashlib.sha1(repr(parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _talker_position(
    mic: NDArray[np.float64],
    dims: NDArray[np.float64],
    distance_m: tuple[float, float],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    for _ in range(100):
        distance = rng.uniform(*distance_m)
        angle = rng.uniform(0, 2 * np.pi)
        position = np.array(
            [
                mic[0] + distance * np.cos(angle),
                mic[1] + distance * np.sin(angle),
                rng.uniform(*TALKER_HEIGHT_M),
            ]
        )
        if np.all(position[:2] > WALL_MARGIN_M) and np.all(
            position[:2] < dims[:2] - WALL_MARGIN_M
        ):
            return position
    # The room is too small for that distance: sit next to the laptop.
    return np.array([mic[0], mic[1] + 0.5, TALKER_HEIGHT_M[0]])


def _room_rirs(
    n_talkers: int,
    rt60_s: float,
    distance_m: tuple[float, float],
    sample_rate: int,
    rng: np.random.Generator,
) -> list[NDArray[np.float64]]:
    """Impulse responses from each talker's place to the microphone of one
    random shoebox room (image-source method)."""
    dims = rng.uniform(ROOM_MIN, ROOM_MAX)
    mic = np.array(
        [
            rng.uniform(1.0, dims[0] - 1.0),
            rng.uniform(1.0, dims[1] - 1.0),
            rng.uniform(*MIC_HEIGHT_M),
        ]
    )
    absorption, max_order = pra.inverse_sabine(rt60_s, dims)
    room = pra.ShoeBox(
        dims,
        fs=sample_rate,
        materials=pra.Material(absorption),
        max_order=max_order,
    )
    for _ in range(n_talkers):
        room.add_source(_talker_position(mic, dims, distance_m, rng))
    room.add_microphone(mic)
    room.compute_rir()
    rirs = room.rir
    if rirs is None:
        msg = "pyroomacoustics computed no impulse responses"
        raise RuntimeError(msg)
    return [np.asarray(rirs[0][k]) for k in range(n_talkers)]


def _place(
    talks: Sequence[_Talk],
    n_samples: int,
    rirs: Sequence[NDArray[np.float64]] | None,
) -> NDArray[np.float64]:
    signal = np.zeros(n_samples)
    for talk in talks:
        audio = talk.audio.astype(np.float64)
        if rirs is not None:
            audio = fftconvolve(audio, rirs[talk.talker])
        stop = min(talk.start + len(audio), n_samples)
        signal[talk.start : stop] += audio[: stop - talk.start]
    return signal


def _tiled(audio: NDArray[np.float64], n: int, rng: np.random.Generator) -> NDArray:
    """``audio`` repeated to ``n`` samples from a random offset."""
    reps = int(np.ceil(n / len(audio))) + 1
    offset = int(rng.integers(len(audio)))
    return np.tile(audio, reps)[offset : offset + n]


def _clip_noise(
    n: int, clips: Sequence[Path], sample_rate: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Sounding parts of random clips, one after another, each at a random
    level within 12 dB."""
    parts: list[NDArray[np.float64]] = []
    total = 0
    while total < n:
        clip = load_audio(clips[int(rng.integers(len(clips)))], sample_rate)
        intervals = librosa.effects.split(clip, top_db=CLIP_TOP_DB)
        sounding = (
            np.concatenate([clip[a:b] for a, b in intervals])
            if len(intervals)
            else clip[:0]
        )
        if len(sounding) < sample_rate // 5:
            continue
        sounding = sounding / (np.sqrt(np.mean(sounding**2)) + 1e-12)
        parts.append(sounding.astype(np.float64) * 10 ** (rng.uniform(-6, 6) / 20))
        total += len(sounding)
    return np.concatenate(parts)[:n]


def _babble(
    n: int,
    utterances: Sequence[Utterance],
    sample_rate: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    n_talkers = int(rng.integers(BABBLE_TALKERS[0], BABBLE_TALKERS[1] + 1))
    babble = np.zeros(n)
    for i in rng.choice(len(utterances), size=n_talkers, replace=False):
        audio = load_audio(utterances[int(i)].path, sample_rate).astype(np.float64)
        babble += _tiled(audio / (np.sqrt(np.mean(audio**2)) + 1e-12), n, rng)
    return babble


def _coloured_noise(n: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Power falling as 1/f^beta: white (0), pink (1) up to brown (2)."""
    beta = rng.uniform(0.0, 2.0)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    frequency = np.arange(len(spectrum), dtype=np.float64)
    frequency[0] = 1.0
    return np.fft.irfft(spectrum / frequency ** (beta / 2), n)


def _noise(
    n: int,
    pool: NoisePool,
    sample_rate: int,
    rng: np.random.Generator,
    *,
    speaker: str | None,
) -> NDArray[np.float64]:
    """Environmental sounds; with a babble pool (pretraining) also babble of
    other speakers or coloured noise."""
    babble = [u for u in pool.babble if u.speaker != speaker]
    kind = rng.choice(["clips", "clips", "babble", "coloured"]) if babble else "clips"
    if kind == "babble":
        return _babble(n, babble, sample_rate, rng)
    if kind == "coloured":
        return _coloured_noise(n, rng)
    return _clip_noise(n, pool.clips, sample_rate, rng)


def _peaking(
    centre_hz: float, gain_db: float, q: float, sample_rate: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Peaking equaliser biquad (Audio EQ Cookbook); scipy has none with gain."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * centre_hz / sample_rate
    alpha = np.sin(w0) / (2 * q)
    b_coeffs = np.array([1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a])
    a_coeffs = np.array([1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a])
    return b_coeffs / a_coeffs[0], a_coeffs / a_coeffs[0]


def _laptop(
    signal: NDArray[np.float64],
    speech: NDArray[np.bool_],
    sample_rate: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    highpass = butter(
        2, rng.uniform(*LAPTOP_HIGHPASS_HZ), "highpass", fs=sample_rate, output="sos"
    )
    lowpass = butter(
        4, rng.uniform(*LAPTOP_LOWPASS_HZ), "lowpass", fs=sample_rate, output="sos"
    )
    out = sosfilt(lowpass, sosfilt(highpass, signal))
    for _ in range(int(rng.integers(2, 4))):
        centre = np.exp(rng.uniform(*np.log(LAPTOP_PEAK_HZ)))
        b, a = _peaking(
            centre,
            rng.uniform(-LAPTOP_PEAK_DB, LAPTOP_PEAK_DB),
            rng.uniform(0.7, 2.0),
            sample_rate,
        )
        out = lfilter(b, a, out)
    out = out * LAPTOP_RMS / (np.sqrt(np.mean(out[speech] ** 2)) + 1e-12)
    out = LAPTOP_LIMIT * np.tanh(out / LAPTOP_LIMIT)
    hiss_db = rng.uniform(*LAPTOP_HISS_SNR_DB)
    hiss = rng.standard_normal(len(out)) * LAPTOP_RMS * 10 ** (-hiss_db / 20)
    return out + hiss


def _degrade(
    talks: Sequence[_Talk],
    n_samples: int,
    degradation: Degradation,
    pool: NoisePool,
    sample_rate: int,
    rng: np.random.Generator,
    *,
    speaker: str | None = None,
) -> NDArray[np.float32]:
    speech = np.zeros(n_samples, dtype=bool)
    for talk in talks:
        speech[talk.start : talk.start + len(talk.audio)] = True
    signal = _place(talks, n_samples, rirs=None)
    speech_power = float(np.mean(signal[speech] ** 2))
    if degradation.rt60_s is not None:
        rirs = _room_rirs(
            1 + max(t.talker for t in talks),
            degradation.rt60_s,
            degradation.distance_m,
            sample_rate,
            rng,
        )
        signal = _place(talks, n_samples, rirs)
        # Same speech level as before: the distance shows in the reverberation,
        # and relative levels of the talkers stay.
        signal *= np.sqrt(speech_power / (np.mean(signal[speech] ** 2) + 1e-20))
    if degradation.snr_db is not None:
        noise = _noise(n_samples, pool, sample_rate, rng, speaker=speaker)
        scale = (
            speech_power / (np.mean(noise**2) + 1e-20) / 10 ** (degradation.snr_db / 10)
        )
        signal = signal + noise * np.sqrt(scale)
    if degradation.laptop:
        signal = _laptop(signal, speech, sample_rate, rng)
    return signal.astype(np.float32)


def degrade_conversation(
    conversation: Conversation,
    degradation: Degradation,
    pool: NoisePool,
    sample_rate: int,
    *,
    seed: int,
) -> NDArray[np.float32]:
    """The conversation as ``conversations.render`` lays it out, recorded
    through ``degradation``: in one room, each talker at their own place."""
    rng = _seeded(seed, conversation, degradation)
    talkers = sorted({s.utterance.speaker for s in conversation.segments})
    talks = [
        _Talk(
            talkers.index(s.utterance.speaker),
            round(s.start_s * sample_rate),
            load_audio(s.utterance.path, sample_rate),
        )
        for s in conversation.segments
    ]
    n_samples = round(conversation.duration_s * sample_rate)
    return _degrade(talks, n_samples, degradation, pool, sample_rate, rng)


def _pool_key(pool: NoisePool) -> str:
    return hashlib.sha1(repr(pool).encode()).hexdigest()[:12]


def _degraded_frames(
    conversation: Conversation,
    degradation: Degradation,
    pool: NoisePool,
    features: FeatureConfig,
    seed: int,
    cache_dir: Path | None,
) -> FrameFeatures:
    cache = None
    if cache_dir is not None:
        key = hashlib.sha1(
            f"v{FEATURE_VERSION} {conversation!r} {degradation!r} {features!r} "
            f"{seed} {_pool_key(pool)}".encode()
        ).hexdigest()
        cache = cache_dir / "degraded" / f"{key[:16]}.npz"
        if cache.is_file():
            return load_frames(cache)
    signal = degrade_conversation(
        conversation, degradation, pool, features.sample_rate, seed=seed
    )
    frames = stream_features(signal, features)
    if cache is not None:
        save_frames(cache, frames)
    return frames


def stream_degraded(
    conversations: Sequence[Conversation],
    degradation: Degradation,
    pool: NoisePool,
    features: FeatureConfig,
    *,
    seed: int,
    cache_dir: Path | None = None,
    n_jobs: int = -1,
) -> tuple[FrameFeatures, ...]:
    """Features of the degraded conversations, computed as the live stream does."""
    tasks = (
        joblib.delayed(_degraded_frames)(
            c, degradation, pool, features, seed, cache_dir
        )
        for c in conversations
    )
    return tuple(joblib.Parallel(n_jobs=n_jobs)(tasks))


def random_degradation(config: AugmentConfig, rng: np.random.Generator) -> Degradation:
    """A pretraining copy's path: each stage by chance, at least one."""
    while True:
        reverb, noise, laptop = rng.random(3) < (REVERB_P, NOISE_P, LAPTOP_P)
        if reverb or noise or laptop:
            break
    return Degradation(
        rt60_s=float(rng.uniform(*config.rt60_s)) if reverb else None,
        distance_m=config.distance_m,
        snr_db=float(rng.uniform(*config.snr_db)) if noise else None,
        laptop=bool(laptop),
    )


def degrade_utterance(
    utterance: Utterance,
    config: AugmentConfig,
    pool: NoisePool,
    sample_rate: int,
    *,
    copy: int,
) -> NDArray[np.float32]:
    rng = _seeded(config.seed, copy, utterance.utterance_id)
    degradation = random_degradation(config, rng)
    audio = load_audio(utterance.path, sample_rate)
    return _degrade(
        [_Talk(0, 0, audio)],
        len(audio),
        degradation,
        pool,
        sample_rate,
        rng,
        speaker=utterance.speaker,
    )


def _augmented_frames(
    utterance: Utterance,
    config: AugmentConfig,
    pool: NoisePool,
    features: FeatureConfig,
    copy: int,
    cache_dir: Path | None,
) -> FrameFeatures:
    cache = None
    if cache_dir is not None:
        key = hashlib.sha1(
            f"v{FEATURE_VERSION} {config!r} {features!r} {_pool_key(pool)}".encode()
        ).hexdigest()[:12]
        source = hashlib.sha1(str(utterance.path.resolve()).encode()).hexdigest()[:8]
        cache = (
            cache_dir
            / "augmented"
            / key
            / utterance.speaker
            / f"{utterance.path.stem}-{source}-{copy}.npz"
        )
        if cache.is_file():
            return load_frames(cache)
    signal = degrade_utterance(utterance, config, pool, features.sample_rate, copy=copy)
    frames = stream_features(signal, features)
    if cache is not None:
        save_frames(cache, frames)
    return frames


def extract_augmented(
    utterances: Sequence[Utterance],
    config: AugmentConfig,
    pool: NoisePool,
    features: FeatureConfig,
    *,
    copy: int,
    cache_dir: Path | None = None,
    n_jobs: int = -1,
) -> tuple[FrameFeatures, ...]:
    """Features of one degraded copy of each utterance (copy 0, 1, ...)."""
    tasks = (
        joblib.delayed(_augmented_frames)(u, config, pool, features, copy, cache_dir)
        for u in utterances
    )
    return tuple(joblib.Parallel(n_jobs=n_jobs)(tasks))
