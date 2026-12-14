"""Enrolment: known voices, summed into centroids that name the online
speakers resembling them (``diarization.enrolled_names``). The clustering is
unchanged, so unknown voices still open new speakers (open set).

Enrolment recordings go through the same streaming path and window as the live
steps, so a centroid averages exactly the kind of embedding it is compared with.
"""

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from speakerid.data import load_audio
from speakerid.features import stream_features
from speakerid.protocol import (
    Conversation,
    DiarizerModel,
    EnrolledSpeaker,
    Segment,
    Step,
    Utterance,
)
from speakerid.streaming import embed_steps

ENROLLED_FOLDER = "enrolled"
# Silence between the utterances of an enrolment recording.
PAUSE_S = 0.3


def held_out_utterances(
    utterances: Sequence[Utterance],
    conversations: Sequence[Conversation],
    n: int,
    *,
    seed: int,
) -> dict[str, tuple[Utterance, ...]]:
    """Per speaker, ``n`` utterances that no conversation uses."""
    used = {s.utterance.path for c in conversations for s in c.segments}
    rng = np.random.default_rng(seed)
    held_out: dict[str, tuple[Utterance, ...]] = {}
    for speaker in sorted({u.speaker for u in utterances}):
        unused = [u for u in utterances if u.speaker == speaker and u.path not in used]
        if len(unused) < n:
            msg = f"{speaker}: only {len(unused)} utterances left for enrolment"
            raise ValueError(msg)
        held_out[speaker] = tuple(unused[i] for i in rng.permutation(len(unused))[:n])
    return held_out


def enrolment_recording(speaker: str, utterances: Sequence[Utterance]) -> Conversation:
    """The utterances one after another, as a one-speaker recording."""
    segments, cursor = [], PAUSE_S
    for turn, utterance in enumerate(utterances):
        end = cursor + sf.info(utterance.path).duration
        segments.append(Segment(utterance, start_s=cursor, end_s=end, turn=turn))
        cursor = end + PAUSE_S
    return Conversation(f"enrol-{speaker}", tuple(segments), duration_s=cursor)


def enrol_steps(name: str, steps: Sequence[Step]) -> EnrolledSpeaker:
    embeddings = [s.embedding for s in steps if s.embedding is not None]
    if not embeddings:
        msg = f"{name}: the enrolment recording holds no usable speech"
        raise ValueError(msg)
    return EnrolledSpeaker(
        name=name, embedding_sum=np.sum(embeddings, axis=0), n_steps=len(embeddings)
    )


def enrol_audio(
    name: str, audio: NDArray[np.float32], model: DiarizerModel
) -> EnrolledSpeaker:
    frames = stream_features(audio, model.features)
    steps = embed_steps(
        frames, model.embedder, features=model.features, vad=model.vad, audio=audio
    )
    return enrol_steps(name, steps)


def save_enrolment(
    run_dir: Path, name: str, audio: NDArray[np.float32], sample_rate: int
) -> Path:
    folder = run_dir / ENROLLED_FOLDER / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S}.wav"
    sf.write(path, audio, sample_rate)
    return path


def load_enrolled(run_dir: Path, model: DiarizerModel) -> tuple[EnrolledSpeaker, ...]:
    """Every ``<run_dir>/enrolled/<name>/*.wav``, embedded with the model, one
    speaker per folder. Embedding at load time keeps the enrolments valid when
    the model is refitted."""
    rate = model.features.sample_rate
    pause = np.zeros(round(PAUSE_S * rate), dtype=np.float32)
    speakers = []
    for folder in sorted((run_dir / ENROLLED_FOLDER).glob("*/")):
        recordings = [
            load_audio(p, sample_rate=rate) for p in sorted(folder.glob("*.wav"))
        ]
        if recordings:
            audio = np.concatenate([part for r in recordings for part in (r, pause)])
            speakers.append(enrol_audio(folder.name, audio, model))
    return tuple(speakers)
