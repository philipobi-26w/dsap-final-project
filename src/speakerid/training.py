"""Train one model: pretrain its embedder on the background speakers, then tune
its clustering (and, optionally, its naming thresholds) on dev conversations.
Scoring a trained model is ``testing``'s job."""

from collections.abc import Sequence
from dataclasses import replace
from itertools import product
from pathlib import Path

import joblib
from sklearn.mixture import GaussianMixture

from speakerid.data import list_utterances
from speakerid.embedding import fit_embedder, fit_ubm, voiced_frames
from speakerid.evaluation import total
from speakerid.features import extract_files
from speakerid.protocol import (
    MODES,
    ClusteringConfig,
    DiarizerModel,
    Embedder,
    EmbeddingMethod,
    ExperimentConfig,
    Mode,
    Recordings,
    SpeakerGroups,
    Step,
    TuningConfig,
    VoicedFrames,
)
from speakerid.testing import (
    NAMING_MODES,
    Clusterer,
    NamingConditions,
    clusterer,
    embed_recordings,
    parallel_map,
    score_recordings,
)

MODEL_FILE = "model.joblib"
DELAYED_MODEL_FILE = "model-delayed.joblib"


def load_background(
    config: ExperimentConfig, groups: SpeakerGroups
) -> tuple[VoicedFrames, ...]:
    """The voiced frames of every background file: what pretraining fits on."""
    utterances = list_utterances(
        groups.background,
        config.data,
        files_per_speaker=config.data.background_files_per_speaker,
    )
    frames = extract_files(utterances, config.features, cache_dir=config.cache_dir)
    return tuple(
        voiced_frames(f, u.speaker, config.vad)
        for u, f in zip(utterances, frames, strict=True)
    )


def needs_ubm(method: EmbeddingMethod) -> bool:
    return method in ("ubm", "plda")


def _candidates(
    mode: Mode,
    method: EmbeddingMethod,
    clustering: ClusteringConfig,
    tuning: TuningConfig,
) -> list[ClusteringConfig]:
    """Settings tried on dev, in the order that wins ties: lower thresholds,
    fewer confirmation steps, no merging first."""
    # Spectral clustering's threshold is a percentile whatever the scoring.
    thresholds = (
        tuning.plda_thresholds
        if method == "plda" and mode != "spectral"
        else tuning.thresholds
    )
    if mode == "spectral":
        return [replace(clustering, spectral_threshold=t) for t in thresholds]
    grid = product(thresholds, tuning.confirm_steps, (False, True))
    if mode == "online":
        return [
            replace(clustering, online_threshold=t, confirm_steps=k, merge_speakers=m)
            for t, k, m in grid
        ]
    return [
        replace(
            clustering,
            delayed_threshold=t,
            delayed_confirm_steps=k,
            delayed_merge_speakers=m,
        )
        for t, k, m in grid
    ]


def _tune(
    candidates: Sequence[ClusteringConfig],
    steps: list[list[Step]],
    recordings: Recordings,
    cluster: Clusterer,
    hop_s: float,
) -> ClusteringConfig:
    """The candidate with the lowest pooled DER (the first of equal ones);
    the candidates are scored in parallel."""
    truth = recordings.truth
    ders = parallel_map(
        lambda candidate: (
            total(score_recordings(steps, truth, cluster, candidate, hop_s)).der
        ),
        candidates,
    )
    return candidates[ders.index(min(ders))]


def tune_clustering(
    embedder: Embedder,
    steps: list[list[Step]],
    recordings: Recordings,
    config: ExperimentConfig,
    *,
    modes: Sequence[Mode] = MODES,
) -> ClusteringConfig:
    """``config.clustering`` with the settings of each mode tuned on these
    (dev) recordings; every mode has its own fields."""
    clustering = config.clustering
    for mode in modes:
        clustering = _tune(
            _candidates(mode, embedder.config.method, clustering, config.tuning),
            steps,
            recordings,
            clusterer(mode, embedder),
            config.features.hop_s,
        )
    return clustering


def _with_enrolled_threshold(
    mode: Mode, clustering: ClusteringConfig, threshold: float
) -> ClusteringConfig:
    if mode == "online":
        return replace(clustering, enrolled_threshold=threshold)
    return replace(clustering, delayed_enrolled_threshold=threshold)


def tune_enrolment(
    model: DiarizerModel,
    dev: Recordings,
    config: ExperimentConfig,
) -> DiarizerModel:
    """The model with one naming threshold per mode tuned on the dev speakers
    (``model.groups.dev``), each enrolled from held-out utterances, pooled over
    all enrolled sets: the one naming the most enrolled speech correctly while
    giving at most ``max_false_acceptance`` of the unknown speech an enrolled
    name. The clustering is left as it is."""
    conditions = NamingConditions(model.groups.dev, dev, model, config)
    clustering = model.clustering
    for mode in NAMING_MODES:
        candidates = [
            _with_enrolled_threshold(mode, clustering, t)
            for t in config.tuning.thresholds
        ]
        scores = parallel_map(
            lambda candidate, mode=mode: conditions.score(
                mode, candidate, model.embedder, model.features.hop_s
            ),
            candidates,
        )
        scored = list(zip(candidates, scores, strict=True))
        allowed = [
            (c, e)
            for c, e in scored
            if e.false_acceptance <= config.enrolment.max_false_acceptance
        ]
        clustering = (
            max(allowed, key=lambda row: row[1].identification_accuracy)[0]
            if allowed
            else min(scored, key=lambda row: row[1].false_acceptance)[0]
        )
    return replace(model, clustering=clustering)


def train(
    config: ExperimentConfig,
    groups: SpeakerGroups,
    *,
    background: Sequence[VoicedFrames],
    dev: Recordings,
    ubm: GaussianMixture | None = None,
    enrolment: bool = False,
) -> DiarizerModel:
    """The model of ``config.embedding`` (method and window): its embedder
    fitted on the background speakers (with ``ubm``, or a UBM fitted here if
    the method needs one), its clustering tuned on the dev recordings, and with
    ``enrolment`` its naming thresholds too."""
    embedding = config.embedding
    if ubm is None and needs_ubm(embedding.method):
        ubm = fit_ubm(background, embedding)
    embedder = fit_embedder(background, embedding, hop_s=config.features.hop_s, ubm=ubm)
    steps = embed_recordings(dev, embedder, features=config.features, vad=config.vad)
    model = DiarizerModel(
        features=config.features,
        vad=config.vad,
        embedder=embedder,
        clustering=tune_clustering(embedder, steps, dev, config),
        groups=groups,
    )
    return tune_enrolment(model, dev, config) if enrolment else model


def save_model(model: DiarizerModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def read_model(path: Path) -> DiarizerModel:
    if not path.is_file():
        msg = f"{path} not found; train it first (`scripts/train.py`)"
        raise FileNotFoundError(msg)
    model = joblib.load(path)
    if not hasattr(model, "groups"):
        msg = f"{path} predates DiarizerModel.groups; train it again"
        raise ValueError(msg)
    return model


def load_model(run_dir: Path, *, delayed: bool = False) -> DiarizerModel:
    """The run's model for the online mode, or with ``delayed`` the one for the
    delayed mode."""
    return read_model(run_dir / (DELAYED_MODEL_FILE if delayed else MODEL_FILE))
