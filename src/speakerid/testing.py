"""Test a trained model: stream a group's conversations through it and score
the DER of every mode, and how well it names enrolled speakers. Nothing here
learns; the model and its settings come from ``training``."""

from collections.abc import Callable, Sequence
from itertools import product

import joblib
import numpy as np
import pandas as pd

from speakerid.conversations import (
    build_conversations,
    frame_truth,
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
    return Recordings(conversations, frames, truth)


def embed_recordings(
    recordings: Recordings,
    embedder: Embedder,
    *,
    features: FeatureConfig,
    vad: VadConfig,
) -> list[list[Step]]:
    """The steps of every recording, as the live stream produces them."""
    tasks = (
        joblib.delayed(embed_steps)(frames, embedder, features=features, vad=vad)
        for frames in recordings.frames
    )
    return list(joblib.Parallel(n_jobs=-1)(tasks))


type Clusterer = Callable[[Sequence[Step], ClusteringConfig], list[int | None]]
type OnlineCache = dict[tuple[int, float, int, bool], list[int | None]]


def clusterer(mode: Mode, embedder: Embedder, cache: OnlineCache) -> Clusterer:
    """The mode's clustering of one recording's steps."""
    similarity = embedder.similarity
    embedding = embedder.config

    # Tuning runs the online clusterer with the same settings for several
    # candidates, so its labels are computed once per recording and setting.
    def online(steps: Sequence[Step], config: ClusteringConfig) -> list[int | None]:
        key = (
            id(steps),
            config.online_threshold,
            config.confirm_steps,
            config.merge_speakers,
        )
        if key not in cache:
            cache[key] = cluster_online(steps, config, similarity=similarity)
        return cache[key]

    if mode == "online":
        return online
    if mode == "delayed":
        return lambda steps, config: cluster_delayed(
            steps, config, similarity=similarity, embedding=embedding
        )
    return lambda steps, config: cluster_spectral(
        steps, config, similarity=similarity, centre_shift=centre_shift(embedding)
    )


def score_recordings(
    steps: list[list[Step]],
    recordings: Recordings,
    cluster: Clusterer,
    clustering: ClusteringConfig,
    hop_s: float,
) -> list[DiarizationScores]:
    return [
        score_diarization(
            truth, frame_labels(s, cluster(s, clustering), len(truth), hop_s)
        )
        for s, truth in zip(steps, recordings.truth, strict=True)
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
    cluster = clusterer(mode, embedder, {})
    return mode_setting(mode, clustering) | _row(
        score_recordings(steps, recordings, cluster, clustering, hop_s)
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
        recordings, model.embedder, features=model.features, vad=model.vad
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
    return {
        speaker: enrol_steps(
            speaker,
            embed_steps(f, model.embedder, features=model.features, vad=model.vad),
        )
        for speaker, f in zip(held_out, frames, strict=True)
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
    """A group's steps, recordings and enrolled speakers, with who of them is
    enrolled per random set: what naming is scored on."""

    def __init__(
        self,
        speakers: tuple[str, ...],
        recordings: Recordings,
        model: DiarizerModel,
        config: ExperimentConfig,
    ) -> None:
        self.recordings = recordings
        self.steps = embed_recordings(
            recordings, model.embedder, features=model.features, vad=model.vad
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
            for s, truth in zip(self.steps, self.recordings.truth, strict=True):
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
    rows = []
    for mode, n in product(NAMING_MODES, config.enrolment.n_enrolled):
        named = conditions.score(
            mode,
            model.clustering,
            model.embedder,
            model.features.hop_s,
            n_enrolled=n,
        )
        clustering = (
            model.clustering if mode == "online" else as_delayed(model.clustering)
        )
        rows.append(
            {
                "mode": mode,
                "n_enrolled": n,
                "enrolled_threshold": clustering.enrolled_threshold,
                "identification_accuracy": named.identification_accuracy,
                "false_acceptance": named.false_acceptance,
            }
        )
    return pd.DataFrame(rows)
