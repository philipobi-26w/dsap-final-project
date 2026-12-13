"""Synthetic conversations: held-out utterances of several speakers, taking turns."""

import hashlib
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from numpy.typing import NDArray

from speakerid.data import load_audio
from speakerid.features import (
    FEATURE_VERSION,
    load_frames,
    save_frames,
    stream_features,
)
from speakerid.protocol import (
    Conversation,
    ConversationConfig,
    FeatureConfig,
    FrameFeatures,
    Segment,
    Utterance,
)


def _pools(
    utterances: Sequence[Utterance], rng: np.random.Generator
) -> dict[str, list[Utterance]]:
    pools: dict[str, list[Utterance]] = {}
    for speaker in sorted({u.speaker for u in utterances}):
        own = [u for u in utterances if u.speaker == speaker]
        pools[speaker] = [own[i] for i in rng.permutation(len(own))]
    return pools


def _build_one(
    conversation_id: str,
    pools: dict[str, list[Utterance]],
    config: ConversationConfig,
    rng: np.random.Generator,
) -> Conversation:
    available = [s for s, pool in pools.items() if pool]
    if len(available) < config.speakers_per_conversation:
        msg = (
            f"{conversation_id}: only {len(available)} speakers have utterances "
            "left; lower n_conversations, n_turns or max_utterances_per_turn"
        )
        raise ValueError(msg)
    speakers = sorted(
        str(s)
        for s in rng.choice(
            available, size=config.speakers_per_conversation, replace=False
        )
    )

    segments: list[Segment] = []
    cursor = float(rng.uniform(*config.pause_s))
    previous: str | None = None
    for turn in range(config.n_turns):
        choices = [s for s in speakers if s != previous and pools[s]]
        if not choices:
            msg = f"{conversation_id}: ran out of utterances in turn {turn}"
            raise ValueError(msg)
        speaker = str(rng.choice(choices))
        n_utterances = int(rng.integers(1, config.max_utterances_per_turn + 1))
        for _ in range(min(n_utterances, len(pools[speaker]))):
            utterance = pools[speaker].pop()
            end = cursor + sf.info(utterance.path).duration
            segments.append(Segment(utterance, start_s=cursor, end_s=end, turn=turn))
            cursor = end + float(rng.uniform(*config.pause_s))
        previous = speaker
    return Conversation(conversation_id, segments=tuple(segments), duration_s=cursor)


def build_conversations(
    utterances: Sequence[Utterance], config: ConversationConfig
) -> tuple[Conversation, ...]:
    """Each utterance is used at most once across all conversations, and
    consecutive turns always belong to different speakers."""
    rng = np.random.default_rng(config.seed)
    pools = _pools(utterances, rng)
    return tuple(
        _build_one(f"conv{index:03d}", pools, config, rng)
        for index in range(config.n_conversations)
    )


def render(conversation: Conversation, sample_rate: int) -> NDArray[np.float32]:
    # Pauses are digital silence; the VAD drops them like any unvoiced frame.
    signal = np.zeros(round(conversation.duration_s * sample_rate), dtype=np.float32)
    for segment in conversation.segments:
        audio = load_audio(segment.utterance.path, sample_rate=sample_rate)
        start = round(segment.start_s * sample_rate)
        stop = min(start + len(audio), len(signal))
        signal[start:stop] = audio[: stop - start]
    return signal


# VCTK files keep up to ~1 s of near-silence (breath, room) before and after
# the sentence, 35-40 dB below the speech. The truth starts and ends where the
# file comes within this much of its loudest frame, about where a person
# labelling the recording would put the boundaries.
TRUTH_TOP_DB = 30.0
# Frames of the trimming (30 ms / 10 ms at 16 kHz).
TRIM_RATE = 16_000
TRIM_FRAME, TRIM_HOP = 480, 160


@cache
def speech_span(path: Path) -> tuple[float, float]:
    """Start and end (s) of the sentence within an utterance's file."""
    audio = load_audio(path, TRIM_RATE)
    _, (start, end) = librosa.effects.trim(
        audio, top_db=TRUTH_TOP_DB, frame_length=TRIM_FRAME, hop_length=TRIM_HOP
    )
    return start / TRIM_RATE, end / TRIM_RATE


def frame_truth(
    conversation: Conversation, n_frames: int, hop_s: float
) -> NDArray[np.str_]:
    """True speaker of every frame, "" in pauses and in the silence at both
    ends of each file."""
    # Frame i is centred at i * hop (librosa's center=True framing).
    centres = np.arange(n_frames) * hop_s
    width = max(len(s.utterance.speaker) for s in conversation.segments)
    speaker = np.full(n_frames, "", dtype=f"<U{width}")
    for segment in conversation.segments:
        first, last = speech_span(segment.utterance.path)
        inside = (centres >= segment.start_s + first) & (
            centres < min(segment.start_s + last, segment.end_s)
        )
        speaker[inside] = segment.utterance.speaker
    return speaker


def _cache_path(
    cache_dir: Path, conversation: Conversation, config: FeatureConfig
) -> Path:
    key = hashlib.sha1(
        f"v{FEATURE_VERSION} {conversation!r} {config!r}".encode()
    ).hexdigest()
    return cache_dir / "conversations" / f"{key[:16]}.npz"


def _stream_conversation(
    conversation: Conversation, config: FeatureConfig, cache_dir: Path | None
) -> FrameFeatures:
    cache = None if cache_dir is None else _cache_path(cache_dir, conversation, config)
    if cache is not None and cache.is_file():
        return load_frames(cache)
    frames = stream_features(render(conversation, config.sample_rate), config)
    if cache is not None:
        save_frames(cache, frames)
    return frames


def stream_conversations(
    conversations: Sequence[Conversation],
    config: FeatureConfig,
    *,
    cache_dir: Path | None = None,
    n_jobs: int = -1,
) -> tuple[FrameFeatures, ...]:
    """Features of the rendered conversations, computed as the live stream does."""
    tasks = (
        joblib.delayed(_stream_conversation)(c, config, cache_dir)
        for c in conversations
    )
    return tuple(joblib.Parallel(n_jobs=n_jobs)(tasks))


def conversation_table(conversations: Sequence[Conversation]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "conversation_id": c.conversation_id,
                "turn": s.turn,
                "speaker": s.utterance.speaker,
                "utterance_id": s.utterance.utterance_id,
                "start_s": s.start_s,
                "end_s": s.end_s,
            }
            for c in conversations
            for s in c.segments
        ]
    )
