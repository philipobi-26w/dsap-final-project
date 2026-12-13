"""Compose the stages: pretrain on the background speakers, tune on dev
conversations, report the DER on eval conversations, and save the best setting
for the live demo."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from numpy.typing import NDArray
from sklearn.mixture import GaussianMixture

from speakerid.conversations import (
    build_conversations,
    conversation_table,
    frame_truth,
    render,
    stream_conversations,
)
from speakerid.data import (
    list_utterances,
    save_groups,
    split_speakers,
)
from speakerid.diarization import (
    as_delayed,
    centre_shift,
    cluster_delayed,
    cluster_online,
    cluster_spectral,
    name_online,
)
from speakerid.embedding import fit_embedder, fit_ubm, voiced_frames
from speakerid.enrolment import enrol_steps, enrolment_recording, held_out_utterances
from speakerid.evaluation import (
    frame_labels,
    score_diarization,
    score_enrolment,
    total,
    total_enrolment,
)
from speakerid.features import extract_files
from speakerid.protocol import (
    MODES,
    ClusteringConfig,
    Conversation,
    DiarizationResult,
    DiarizationScores,
    DiarizerModel,
    Embedder,
    EmbeddingMethod,
    EnrolledSpeaker,
    EnrolmentConfig,
    EnrolmentScores,
    ExperimentConfig,
    FrameFeatures,
    Mode,
    SpeakerGroups,
    Step,
    TuningConfig,
    VoicedFrames,
)
from speakerid.streaming import embed_steps

MODEL_FILE = "model.joblib"
DELAYED_MODEL_FILE = "model-delayed.joblib"
ENROLMENT_FILE = "enrolment.csv"


@dataclass(frozen=True)
class _Recordings:
    conversations: tuple[Conversation, ...]
    frames: tuple[FrameFeatures, ...]
    truth: tuple[NDArray[np.str_], ...]


def load_background(
    config: ExperimentConfig, groups: SpeakerGroups
) -> tuple[VoicedFrames, ...]:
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


def _recordings(speakers: tuple[str, ...], config: ExperimentConfig) -> _Recordings:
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
    return _Recordings(conversations, frames, truth)


def _steps(
    recordings: _Recordings, embedder: Embedder, config: ExperimentConfig
) -> list[list[Step]]:
    tasks = (
        joblib.delayed(embed_steps)(
            frames, embedder, features=config.features, vad=config.vad
        )
        for frames in recordings.frames
    )
    return list(joblib.Parallel(n_jobs=-1)(tasks))


type _Clusterer = Callable[[Sequence[Step], ClusteringConfig], list[int | None]]
type _OnlineCache = dict[tuple[int, float, int, bool], list[int | None]]


def _clusterer(mode: Mode, embedder: Embedder, cache: _OnlineCache) -> _Clusterer:
    similarity = embedder.similarity
    embedding = embedder.config

    # The grid runs the online clusterer with the same settings for several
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


def _setting(mode: Mode, clustering: ClusteringConfig) -> dict[str, float | None]:
    """The tuned values of a mode, for the result tables."""
    if mode == "spectral":
        return {"threshold": clustering.spectral_threshold}
    online = clustering if mode == "online" else as_delayed(clustering)
    return {
        "threshold": online.online_threshold,
        "confirm_steps": online.confirm_steps,
        "merge_speakers": online.merge_speakers,
    }


def _score(
    steps: list[list[Step]],
    recordings: _Recordings,
    cluster: _Clusterer,
    clustering: ClusteringConfig,
    hop_s: float,
) -> list[DiarizationScores]:
    return [
        score_diarization(
            truth, frame_labels(s, cluster(s, clustering), len(truth), hop_s)
        )
        for s, truth in zip(steps, recordings.truth, strict=True)
    ]


def _tune(
    candidates: Sequence[ClusteringConfig],
    steps: list[list[Step]],
    recordings: _Recordings,
    cluster: _Clusterer,
    hop_s: float,
) -> ClusteringConfig:
    """The candidate with the lowest pooled DER (the first of equal ones)."""
    return min(
        candidates,
        key=lambda candidate: (
            total(_score(steps, recordings, cluster, candidate, hop_s)).der
        ),
    )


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


def _split(config: ExperimentConfig) -> SpeakerGroups:
    groups = split_speakers(config.data)
    print(
        f"{len(groups.background)} background, {len(groups.dev)} dev, "
        f"{len(groups.eval)} eval speakers",
        flush=True,
    )
    return groups


def _fit_ubm_if_needed(
    background: Sequence[VoicedFrames], config: ExperimentConfig
) -> GaussianMixture | None:
    if not {"ubm", "plda"} & set(config.tuning.methods):
        return None
    print("fitting the UBM", flush=True)
    return fit_ubm(background, config.embedding)


def run_diarization(config: ExperimentConfig) -> DiarizationResult:
    groups = _split(config)
    background = load_background(config, groups)
    dev = _recordings(groups.dev, config)
    eval_ = _recordings(groups.eval, config)
    hop_s = config.features.hop_s

    ubm = _fit_ubm_if_needed(background, config)

    dev_rows, eval_rows = [], []
    # Per mode that the live demo runs: (dev DER, model) of the best setting.
    best: dict[Mode, tuple[float, DiarizerModel]] = {}
    for method in config.tuning.methods:
        for window_s in config.tuning.window_s:
            embedding = replace(config.embedding, method=method, window_s=window_s)
            embedder = fit_embedder(background, embedding, hop_s=hop_s, ubm=ubm)
            dev_steps = _steps(dev, embedder, config)
            eval_steps = _steps(eval_, embedder, config)
            clustering = config.clustering
            cache: _OnlineCache = {}
            for mode in MODES:
                cluster = _clusterer(mode, embedder, cache)
                clustering = _tune(
                    _candidates(mode, method, clustering, config.tuning),
                    dev_steps,
                    dev,
                    cluster,
                    hop_s,
                )
                setting = {
                    "method": method,
                    "window_s": window_s,
                    "mode": mode,
                } | _setting(mode, clustering)
                dev_rows.append(
                    setting | _row(_score(dev_steps, dev, cluster, clustering, hop_s))
                )
                eval_rows.append(
                    setting
                    | _row(_score(eval_steps, eval_, cluster, clustering, hop_s))
                )
                tuned = ", ".join(
                    f"{name} {value}"
                    for name, value in _setting(mode, clustering).items()
                )
                print(
                    f"{method:5s} {window_s:4.2f} s {mode:8s} {tuned}: "
                    f"dev DER {dev_rows[-1]['der']:.3f}, "
                    f"eval DER {eval_rows[-1]['der']:.3f}",
                    flush=True,
                )
            model = DiarizerModel(
                features=config.features,
                vad=config.vad,
                embedder=embedder,
                clustering=clustering,
            )
            for mode in ("online", "delayed"):
                der = dev_rows[-len(MODES) + MODES.index(mode)]["der"]
                if mode not in best or der < best[mode][0]:
                    best[mode] = (der, model)

    if not best:
        msg = "config.tuning has no method or window length to try"
        raise ValueError(msg)
    _save_inputs(config, groups, dev, eval_)
    return DiarizationResult(
        groups=groups,
        dev=pd.DataFrame(dev_rows),
        eval=pd.DataFrame(eval_rows),
        model=best["online"][1],
        delayed_model=best["delayed"][1],
    )


def _save_inputs(
    config: ExperimentConfig,
    groups: SpeakerGroups,
    dev: _Recordings,
    eval_: _Recordings,
) -> None:
    output_dir = config.output_dir
    save_groups(groups, output_dir / "speakers.csv")
    tables = [
        conversation_table(dev.conversations).assign(group="dev"),
        conversation_table(eval_.conversations).assign(group="eval"),
    ]
    pd.concat(tables).to_csv(output_dir / "conversations.csv", index=False)
    # A rendered eval conversation, with its true turns, to try `live --replay`.
    demo = eval_.conversations[0]
    sf.write(
        output_dir / "demo_conversation.wav",
        render(demo, config.features.sample_rate),
        config.features.sample_rate,
    )
    conversation_table([demo]).to_csv(output_dir / "demo_conversation.csv", index=False)


def save_result(result: DiarizationResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result.dev.to_csv(output_dir / "dev.csv", index=False)
    result.eval.to_csv(output_dir / "eval.csv", index=False)
    joblib.dump(result.model, output_dir / MODEL_FILE)
    joblib.dump(result.delayed_model, output_dir / DELAYED_MODEL_FILE)


def load_model(run_dir: Path, *, delayed: bool = False) -> DiarizerModel:
    """The run's model for the online mode, or with ``delayed`` the one for the
    delayed mode."""
    path = run_dir / (DELAYED_MODEL_FILE if delayed else MODEL_FILE)
    if not path.is_file():
        msg = f"{path} not found; run `python -m speakerid evaluate` first"
        raise FileNotFoundError(msg)
    return joblib.load(path)


def _enrolled(
    speakers: tuple[str, ...],
    recordings: _Recordings,
    embedder: Embedder,
    config: ExperimentConfig,
) -> dict[str, EnrolledSpeaker]:
    """Every group speaker, enrolled from held-out utterances."""
    held_out = held_out_utterances(
        list_utterances(speakers, config.data),
        recordings.conversations,
        config.enrolment.utterances_per_speaker,
        seed=config.enrolment.seed,
    )
    enrolment = [enrolment_recording(s, u) for s, u in held_out.items()]
    frames = stream_conversations(
        enrolment, config.features, cache_dir=config.cache_dir
    )
    return {
        speaker: enrol_steps(
            speaker,
            embed_steps(f, embedder, features=config.features, vad=config.vad),
        )
        for speaker, f in zip(held_out, frames, strict=True)
    }


def _with_enrolled_threshold(
    mode: Mode, clustering: ClusteringConfig, threshold: float
) -> ClusteringConfig:
    if mode == "online":
        return replace(clustering, enrolled_threshold=threshold)
    return replace(clustering, delayed_enrolled_threshold=threshold)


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


type _Condition = tuple[list[list[Step]], _Recordings, list[EnrolledSpeaker]]


def _naming(
    conditions: Sequence[_Condition],
    mode: Mode,
    clustering: ClusteringConfig,
    embedder: Embedder,
    hop_s: float,
) -> EnrolmentScores:
    """Naming counts pooled over conditions (steps and recordings of a group,
    and who of it is enrolled)."""
    scores = []
    for steps, recordings, enrolled in conditions:
        names = [e.name for e in enrolled]
        for s, truth in zip(steps, recordings.truth, strict=True):
            shown = _shown(s, mode, clustering, embedder, enrolled)
            scores.append(
                score_enrolment(truth, frame_labels(s, shown, len(truth), hop_s), names)
            )
    return total_enrolment(scores)


def _enrolled_sets(
    speakers: Sequence[str], config: EnrolmentConfig, rng: np.random.Generator
) -> list[tuple[int, list[str]]]:
    """(n, the first n of a random order) for every n and ``n_orders`` orders,
    so conversations mix enrolled and unknown voices."""
    sets = []
    for _ in range(config.n_orders):
        order = [speakers[i] for i in rng.permutation(len(speakers))]
        sets += [(n, order[:n]) for n in config.n_enrolled]
    return sets


type _Tuned = dict[tuple[EmbeddingMethod, float], ClusteringConfig]


def run_enrolment(config: ExperimentConfig) -> tuple[pd.DataFrame, _Tuned]:
    """How well enrolled speakers are named, and how often unknown ones are
    taken for them, in the online and delayed modes. Enrolment does not change
    the clustering, so the DER is that of ``run_diarization``. Per method and
    window, the clustering is tuned on dev as there; then one naming
    threshold per mode is tuned on dev, pooled over all enrolled sets: the
    one naming the most enrolled speech correctly while giving at most
    ``max_false_acceptance`` of the unknown speech an enrolled name.

    Returns one row per group, method, window, mode and number of enrolled
    speakers (pooled over the random orders), and the tuned clustering per
    method and window."""
    groups = _split(config)
    background = load_background(config, groups)
    recordings = {
        "dev": (groups.dev, _recordings(groups.dev, config)),
        "eval": (groups.eval, _recordings(groups.eval, config)),
    }
    rng = np.random.default_rng(config.enrolment.seed)
    sets = {
        group: _enrolled_sets(speakers, config.enrolment, rng)
        for group, (speakers, _) in recordings.items()
    }
    ubm = _fit_ubm_if_needed(background, config)
    hop_s = config.features.hop_s
    rows = []
    tuned: _Tuned = {}
    for method, window_s in product(config.tuning.methods, config.tuning.window_s):
        embedding = replace(config.embedding, method=method, window_s=window_s)
        embedder = fit_embedder(background, embedding, hop_s=hop_s, ubm=ubm)
        steps = {g: _steps(r, embedder, config) for g, (_, r) in recordings.items()}
        enrolled = {
            g: _enrolled(speakers, r, embedder, config)
            for g, (speakers, r) in recordings.items()
        }

        # Per group and number of enrolled speakers: one condition per order.
        conditions: dict[tuple[str, int], list[_Condition]] = {}
        for group, (_, group_recordings) in recordings.items():
            for n, who in sets[group]:
                conditions.setdefault((group, n), []).append(
                    (steps[group], group_recordings, [enrolled[group][s] for s in who])
                )
        dev = [c for (g, _), cs in conditions.items() if g == "dev" for c in cs]

        clustering = config.clustering
        for mode in ("online", "delayed"):
            clustering = _tune(
                _candidates(mode, method, clustering, config.tuning),
                steps["dev"],
                recordings["dev"][1],
                _clusterer(mode, embedder, {}),
                hop_s,
            )
            scored = [
                (
                    candidate,
                    _naming(dev, mode, candidate, embedder, hop_s),
                )
                for candidate in (
                    _with_enrolled_threshold(mode, clustering, t)
                    for t in config.tuning.thresholds
                )
            ]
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
            threshold = (
                clustering if mode == "online" else as_delayed(clustering)
            ).enrolled_threshold
            for n, group in product(config.enrolment.n_enrolled, recordings):
                named = _naming(conditions[group, n], mode, clustering, embedder, hop_s)
                rows.append(
                    {
                        "group": group,
                        "method": method,
                        "window_s": window_s,
                        "mode": mode,
                        "n_enrolled": n,
                        "enrolled_threshold": threshold,
                        "identification_accuracy": named.identification_accuracy,
                        "false_acceptance": named.false_acceptance,
                    }
                )
                print(
                    f"{method:5s} {window_s:4.2f} s {mode:8s} {group:4s} "
                    f"{n:2d} enrolled, threshold {threshold}: identified "
                    f"{named.identification_accuracy:.3f}, falsely accepted "
                    f"{named.false_acceptance:.3f}",
                    flush=True,
                )
        tuned[method, window_s] = clustering
    return pd.DataFrame(rows), tuned


def save_enrolment_result(
    table: pd.DataFrame, tuned: _Tuned, config: ExperimentConfig
) -> None:
    """Writes the table and, for each of the run's saved models whose method
    and window were evaluated, their tuned enrolled thresholds into the
    model, for the live demo."""
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / ENROLMENT_FILE, index=False)
    for name in (MODEL_FILE, DELAYED_MODEL_FILE):
        path = output_dir / name
        if not path.is_file():
            continue
        model: DiarizerModel = joblib.load(path)
        embedding = model.embedder.config
        clustering = tuned.get((embedding.method, embedding.window_s))
        if clustering is None:
            print(
                f"{name} uses {embedding.method} at {embedding.window_s} s, "
                "which was not evaluated; its enrolled thresholds stay unset"
            )
            continue
        model = replace(
            model,
            clustering=replace(
                model.clustering,
                enrolled_threshold=clustering.enrolled_threshold,
                delayed_enrolled_threshold=clustering.delayed_enrolled_threshold,
            ),
        )
        joblib.dump(model, path)
        print(
            f"Enrolled thresholds {clustering.enrolled_threshold} (online), "
            f"{clustering.delayed_enrolled_threshold} (delayed) stored in {path}"
        )
