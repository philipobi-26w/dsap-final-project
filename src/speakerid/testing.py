"""Test a trained model: stream a group's conversations through it and score
the DER of every mode, and how well it names enrolled speakers. Nothing here
learns; the model and its settings come from ``training``."""

import math
from collections.abc import Callable, Sequence
from itertools import product

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from speakerid.conversations import (
    build_conversations,
    frame_truth,
    render,
    stream_conversations,
)
from speakerid.data import list_utterances
from speakerid.diarization import (
    as_delayed,
    centre_shift,
    cluster_delayed,
    cluster_online,
    cluster_spectral,
    name_online,
)
from speakerid.enrolment import enrol_steps, enrolment_recording, held_out_utterances
from speakerid.evaluation import (
    frame_labels,
    score_diarization,
    score_enrolment,
    total,
    total_enrolment,
)
from speakerid.protocol import (
    MODES,
    ClusteringConfig,
    DiarizationScores,
    DiarizerModel,
    Embedder,
    EnrolledSpeaker,
    EnrolmentConfig,
    EnrolmentScores,
    ExperimentConfig,
    FeatureConfig,
    Mode,
    Recordings,
    Step,
    VadConfig,
)
from speakerid.streaming import embed_steps


def load_recordings(speakers: tuple[str, ...], config: ExperimentConfig) -> Recordings:
    """The group's synthetic conversations, streamed to features."""
    conversations = build_conversations(
        list_utterances(speakers, config.data), config.conversations
    )
    frames = stream_conversations(
        conversations, config.features, cache_dir=config.cache_dir
    )
    truth = tuple(
        frame_truth(c, f.n_frames, config.features.hop_s)
        for c, f in zip(conversations, frames, strict=True)
    )
    # The waveforms behind the features, rendered again (the feature cache
    # holds no audio): the Silero VAD runs on them.
    audio = tuple(
        joblib.Parallel(n_jobs=-1)(
            joblib.delayed(render)(c, config.features.sample_rate)
            for c in conversations
        )
    )
    return Recordings(conversations, frames, truth, audio)


def embed_recordings(
    recordings: Recordings,
    embedder: Embedder,
    *,
    features: FeatureConfig,
    vad: VadConfig,
) -> list[list[Step]]:
    """The steps of every recording, as the live stream produces them."""
    audios: tuple[NDArray[np.float32] | None, ...] = recordings.audio or (
        (None,) * len(recordings.frames)
    )
    if len(audios) != len(recordings.frames):
        msg = (
            f"recordings carry {len(audios)} waveforms for "
            f"{len(recordings.frames)} feature tuples"
        )
        raise ValueError(msg)
    tasks = (
        joblib.delayed(embed_steps)(
            frames, embedder, features=features, vad=vad, audio=audio
        )
        for frames, audio in zip(recordings.frames, audios, strict=True)
    )
    return list(joblib.Parallel(n_jobs=-1)(tasks))


def parallel_map[T, R](function: Callable[[T], R], items: Sequence[T]) -> list[R]:
    """``function`` of every item, on all cores, in order. The items go out in
    about two batches per core, so what ``function`` holds (the steps, the
    truth) is pickled once per batch rather than once per item."""
    batch_size = max(1, math.ceil(len(items) / (2 * joblib.cpu_count())))
    tasks = (joblib.delayed(function)(item) for item in items)
    return list(joblib.Parallel(n_jobs=-1, batch_size=batch_size)(tasks))


type Clusterer = Callable[[Sequence[Step], ClusteringConfig], list[int | None]]


def clusterer(mode: Mode, embedder: Embedder) -> Clusterer:
    """The mode's clustering of one recording's steps."""
    similarity = embedder.similarity
    embedding = embedder.config
    if mode == "online":
        return lambda steps, config: cluster_online(
            steps, config, similarity=similarity
        )
    if mode == "delayed":
        return lambda steps, config: cluster_delayed(
            steps, config, similarity=similarity, embedding=embedding
        )
    return lambda steps, config: cluster_spectral(
        steps, config, similarity=similarity, centre_shift=centre_shift(embedding)
    )


def score_recordings(
    steps: list[list[Step]],
    truth: Sequence[NDArray[np.str_]],
    cluster: Clusterer,
    clustering: ClusteringConfig,
    hop_s: float,
) -> list[DiarizationScores]:
    return [
        score_diarization(t, frame_labels(s, cluster(s, clustering), len(t), hop_s))
        for s, t in zip(steps, truth, strict=True)
    ]


def mode_setting(mode: Mode, clustering: ClusteringConfig) -> dict[str, float | None]:
    """The tuned values of a mode, for the result tables."""
    if mode == "spectral":
        return {"threshold": clustering.spectral_threshold}
    online = clustering if mode == "online" else as_delayed(clustering)
    return {
        "threshold": online.online_threshold,
        "confirm_steps": online.confirm_steps,
        "merge_speakers": online.merge_speakers,
    }


def _row(scores: list[DiarizationScores]) -> dict[str, float]:
    pooled = total(scores)
    return {
        "der": pooled.der,
        "missed": pooled.missed / pooled.speech,
        "false_alarm": pooled.false_alarm / pooled.speech,
        "confusion": pooled.confusion / pooled.speech,
        "speaker_count_error": float(
            np.mean([abs(s.predicted_speakers - s.true_speakers) for s in scores])
        ),
    }


def score_mode(
    mode: Mode,
    embedder: Embedder,
    steps: list[list[Step]],
    recordings: Recordings,
    clustering: ClusteringConfig,
    *,
    hop_s: float,
) -> dict[str, float | None]:
    """The mode's tuned settings, and its DER (with its parts) and speaker-count
    error pooled over the recordings."""
    cluster = clusterer(mode, embedder)
    return mode_setting(mode, clustering) | _row(
        score_recordings(steps, recordings.truth, cluster, clustering, hop_s)
    )


def evaluate(
    model: DiarizerModel,
    recordings: Recordings,
    *,
    modes: Sequence[Mode] = MODES,
) -> pd.DataFrame:
    """One row per mode: the model's settings, and the DER (with its parts) and
    speaker-count error pooled over the recordings."""
    steps = embed_recordings(
        recordings,
        model.embedder,
        features=model.features,
        vad=model.vad,
    )
    return pd.DataFrame(
        [
            {"mode": mode}
            | score_mode(
                mode,
                model.embedder,
                steps,
                recordings,
                model.clustering,
                hop_s=model.features.hop_s,
            )
            for mode in modes
        ]
    )


# --- enrolment: naming known voices --------------------------------------------

NAMING_MODES: tuple[Mode, ...] = ("online", "delayed")


def enrol_group(
    speakers: tuple[str, ...],
    recordings: Recordings,
    model: DiarizerModel,
    config: ExperimentConfig,
) -> dict[str, EnrolledSpeaker]:
    """Every group speaker, enrolled from utterances no conversation uses."""
    held_out = held_out_utterances(
        list_utterances(speakers, config.data),
        recordings.conversations,
        config.enrolment.utterances_per_speaker,
        seed=config.enrolment.seed,
    )
    enrolment = [enrolment_recording(s, u) for s, u in held_out.items()]
    frames = stream_conversations(enrolment, model.features, cache_dir=config.cache_dir)
    audio = tuple(render(c, model.features.sample_rate) for c in enrolment)
    return {
        speaker: enrol_steps(
            speaker,
            embed_steps(
                f,
                model.embedder,
                features=model.features,
                vad=model.vad,
                audio=a,
            ),
        )
        for speaker, f, a in zip(held_out, frames, audio, strict=True)
    }


def enrolled_sets(
    speakers: Sequence[str], config: EnrolmentConfig
) -> list[tuple[int, list[str]]]:
    """(n, the first n of a random order) for every n and ``n_orders`` orders,
    so conversations mix enrolled and unknown voices."""
    rng = np.random.default_rng(config.seed)
    sets = []
    for _ in range(config.n_orders):
        order = [speakers[i] for i in rng.permutation(len(speakers))]
        sets += [(n, order[:n]) for n in config.n_enrolled]
    return sets


def _shown(
    steps: Sequence[Step],
    mode: Mode,
    clustering: ClusteringConfig,
    embedder: Embedder,
    enrolled: Sequence[EnrolledSpeaker],
) -> list[int | None]:
    """Per step, the enrolled index whose name is shown (None: no name)."""
    if mode == "online":
        config, delay = clustering, None
    else:
        embedding = embedder.config
        config = as_delayed(clustering)
        delay = (round(clustering.delay_s / embedding.step_s), centre_shift(embedding))
    named = name_online(
        steps, config, similarity=embedder.similarity, enrolled=enrolled, delay=delay
    )
    return [None if x is None else x[1] for x in named]


class NamingConditions:
    """A group's steps, truth and enrolled speakers, with who of them is
    enrolled per random set: what naming is scored on."""

    def __init__(
        self,
        speakers: tuple[str, ...],
        recordings: Recordings,
        model: DiarizerModel,
        config: ExperimentConfig,
    ) -> None:
        self.truth = recordings.truth
        self.steps = embed_recordings(
            recordings,
            model.embedder,
            features=model.features,
            vad=model.vad,
        )
        self.enrolled = enrol_group(speakers, recordings, model, config)
        self.sets = enrolled_sets(speakers, config.enrolment)

    def score(
        self,
        mode: Mode,
        clustering: ClusteringConfig,
        embedder: Embedder,
        hop_s: float,
        *,
        n_enrolled: int | None = None,
    ) -> EnrolmentScores:
        """Naming counts pooled over the recordings and the enrolled sets (of
        ``n_enrolled`` speakers, or all sets)."""
        scores = []
        for n, who in self.sets:
            if n_enrolled is not None and n != n_enrolled:
                continue
            enrolled = [self.enrolled[s] for s in who]
            for s, truth in zip(self.steps, self.truth, strict=True):
                shown = _shown(s, mode, clustering, embedder, enrolled)
                scores.append(
                    score_enrolment(
                        truth, frame_labels(s, shown, len(truth), hop_s), who
                    )
                )
        return total_enrolment(scores)


def evaluate_enrolment(
    model: DiarizerModel,
    speakers: tuple[str, ...],
    recordings: Recordings,
    config: ExperimentConfig,
) -> pd.DataFrame:
    """How well the model names enrolled speakers, and how often it gives
    unknown ones an enrolled name, with its own naming thresholds: one row per
    naming mode and number of enrolled speakers (pooled over the random
    orders). Enrolment does not change the clustering, so the DER is that of
    ``evaluate``."""
    conditions = NamingConditions(speakers, recordings, model, config)
    rows = list(product(NAMING_MODES, config.enrolment.n_enrolled))
    scores = parallel_map(
        lambda row: conditions.score(
            row[0],
            model.clustering,
            model.embedder,
            model.features.hop_s,
            n_enrolled=row[1],
        ),
        rows,
    )
    return pd.DataFrame(
        [
            {
                "mode": mode,
                "n_enrolled": n,
                "enrolled_threshold": (
                    model.clustering
                    if mode == "online"
                    else as_delayed(model.clustering)
                ).enrolled_threshold,
                "identification_accuracy": named.identification_accuracy,
                "false_acceptance": named.false_acceptance,
            }
            for (mode, n), named in zip(rows, scores, strict=True)
        ]
    )
