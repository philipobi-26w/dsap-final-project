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
    list_background,
    list_utterances,
    save_groups,
    split_speakers,
)
from speakerid.diarization import (
    as_delayed,
    cluster_offline,
    cluster_online,
    cluster_spectral,
    delay_labels,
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
ENROLMENT_FILE = "enrolment.csv"


@dataclass(frozen=True)
class _Recordings:
    conversations: tuple[Conversation, ...]
    frames: tuple[FrameFeatures, ...]
    truth: tuple[NDArray[np.str_], ...]


def load_background(
    config: ExperimentConfig, groups: SpeakerGroups
) -> tuple[VoicedFrames, ...]:
    utterances = list_background(groups.background, config.data)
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
type _OnlineCache = dict[tuple[int, float, int, bool, float | None], list[int | None]]


def _clusterer(
    mode: Mode,
    embedder: Embedder,
    cache: _OnlineCache,
    enrolled: Sequence[EnrolledSpeaker] = (),
) -> _Clusterer:
    """Clusters steps in the given mode. Online labels are cached per
    recording and setting; use one cache per set of enrolled speakers."""
    similarity = embedder.similarity
    embedding = embedder.config

    # The grid runs the online clusterer with the same settings for the online
    # and the delayed mode, so its labels are computed once per recording.
    def online(steps: Sequence[Step], config: ClusteringConfig) -> list[int | None]:
        key = (
            id(steps),
            config.online_threshold,
            config.confirm_steps,
            config.merge_speakers,
            config.enrolled_threshold,
        )
        if key not in cache:
            cache[key] = cluster_online(
                steps, config, similarity=similarity, enrolled=enrolled
            )
        return cache[key]

    if mode == "online":
        return online
    if mode == "delayed":
        return lambda steps, config: delay_labels(
            steps,
            online(steps, as_delayed(config)),
            round(config.delay_s / embedding.step_s),
        )
    if enrolled:
        msg = f"the {mode} mode does not use enrolled speakers"
        raise ValueError(msg)
    shift = round((embedding.window_s - embedding.step_s) / (2 * embedding.step_s))
    cluster = cluster_offline if mode == "offline" else cluster_spectral
    return lambda steps, config: cluster(
        steps, config, similarity=similarity, centre_shift=shift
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
    if mode == "offline":
        return [replace(clustering, offline_threshold=t) for t in thresholds]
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
    if mode == "offline":
        return {"threshold": clustering.offline_threshold}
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
    enrolled: Sequence[str] = (),
) -> list[DiarizationScores]:
    return [
        score_diarization(
            truth,
            frame_labels(s, cluster(s, clustering), len(truth), hop_s),
            enrolled,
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
    return fit_ubm(background, config.embedding, hop_s=config.features.hop_s)


def run_diarization(config: ExperimentConfig) -> DiarizationResult:
    groups = _split(config)
    background = load_background(config, groups)
    dev = _recordings(groups.dev, config)
    eval_ = _recordings(groups.eval, config)
    hop_s = config.features.hop_s

    ubm = _fit_ubm_if_needed(background, config)

    dev_rows, eval_rows = [], []
    best: tuple[float, DiarizerModel] | None = None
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
            online_dev_der = dev_rows[-len(MODES)]["der"]
            if best is None or online_dev_der < best[0]:
                model = DiarizerModel(
                    features=config.features,
                    vad=config.vad,
                    embedder=embedder,
                    clustering=clustering,
                )
                best = (online_dev_der, model)

    if best is None:
        msg = "config.tuning has no method or window length to try"
        raise ValueError(msg)
    _save_inputs(config, groups, dev, eval_)
    return DiarizationResult(
        groups=groups,
        dev=pd.DataFrame(dev_rows),
        eval=pd.DataFrame(eval_rows),
        model=best[1],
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


def load_model(run_dir: Path) -> DiarizerModel:
    path = run_dir / MODEL_FILE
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


def _score_named(
    steps: list[list[Step]],
    recordings: _Recordings,
    cluster: _Clusterer,
    clustering: ClusteringConfig,
    names: Sequence[str],
    hop_s: float,
) -> dict[str, float]:
    diarization, enrolment = [], []
    for s, truth in zip(steps, recordings.truth, strict=True):
        predicted = frame_labels(s, cluster(s, clustering), len(truth), hop_s)
        diarization.append(score_diarization(truth, predicted, names))
        enrolment.append(score_enrolment(truth, predicted, names))
    named = total_enrolment(enrolment)
    return _row(diarization) | {
        "identification_accuracy": named.identification_accuracy,
        "false_acceptance": named.false_acceptance,
    }


type _Condition = tuple[list[list[Step]], _Recordings, _Clusterer, Sequence[str]]


def _pooled(
    conditions: Sequence[_Condition], candidate: ClusteringConfig, hop_s: float
) -> tuple[DiarizationScores, EnrolmentScores]:
    """DER and naming counts pooled over several conditions (steps,
    recordings, clusterer, enrolled names)."""
    diarization, enrolment = [], []
    for steps, recordings, cluster, names in conditions:
        for s, truth in zip(steps, recordings.truth, strict=True):
            predicted = frame_labels(s, cluster(s, candidate), len(truth), hop_s)
            diarization.append(score_diarization(truth, predicted, names))
            enrolment.append(score_enrolment(truth, predicted, names))
    return total(diarization), total_enrolment(enrolment)


def _tune_naming(
    candidates: Sequence[ClusteringConfig],
    conditions: Sequence[_Condition],
    hop_s: float,
    max_false_acceptance: float,
) -> ClusteringConfig:
    """Of the candidates whose pooled false acceptance stays within the limit,
    the one with the lowest pooled DER; the strictest if none does."""
    scored = [(c, *_pooled(conditions, c, hop_s)) for c in candidates]
    allowed = [
        (c, d) for c, d, e in scored if e.false_acceptance <= max_false_acceptance
    ]
    if not allowed:
        return min(scored, key=lambda row: row[2].false_acceptance)[0]
    return min(allowed, key=lambda row: row[1].der)[0]


def _with_enrolled_threshold(
    mode: Mode, clustering: ClusteringConfig, threshold: float
) -> ClusteringConfig:
    if mode == "online":
        return replace(clustering, enrolled_threshold=threshold)
    return replace(clustering, delayed_enrolled_threshold=threshold)


type _Tuned = dict[tuple[EmbeddingMethod, float], ClusteringConfig]


def run_enrolment(config: ExperimentConfig) -> tuple[pd.DataFrame, _Tuned]:
    """How much enrolling some of the speakers helps the online and delayed
    modes. Per method and window, the settings for unknown voices are tuned on
    dev without enrolment (as in ``run_diarization``); then one enrolled
    threshold per mode is tuned on dev, pooled over every number of enrolled
    speakers, as a deployed system would use it whoever is enrolled. Dev
    conversations enrol dev speakers, eval conversations eval speakers.

    Returns one row per group, method, window, mode and number of enrolled
    speakers, and the tuned clustering per method and window."""
    groups = _split(config)
    background = load_background(config, groups)
    recordings = {
        "dev": (groups.dev, _recordings(groups.dev, config)),
        "eval": (groups.eval, _recordings(groups.eval, config)),
    }
    rng = np.random.default_rng(config.enrolment.seed)
    # The first n of one fixed order per group: the enrolled sets are nested.
    orders = {
        group: [speakers[i] for i in rng.permutation(len(speakers))]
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
        known = {
            (g, n): [enrolled[g][s] for s in orders[g][:n]]
            for g in recordings
            for n in config.enrolment.n_enrolled
        }
        clustering = config.clustering
        for mode in ("online", "delayed"):
            # One cache per enrolled set: the online labels depend on it.
            clusterers = {
                key: _clusterer(mode, embedder, {}, speakers)
                for key, speakers in known.items()
            }
            clustering = _tune(
                _candidates(mode, method, clustering, config.tuning),
                steps["dev"],
                recordings["dev"][1],
                _clusterer(mode, embedder, {}),
                hop_s,
            )
            with_enrolment = [n for n in config.enrolment.n_enrolled if n > 0]
            thresholds = (
                config.tuning.plda_enrolled_thresholds
                if method == "plda"
                else config.tuning.thresholds
            )

            if with_enrolment:
                clustering = _tune_naming(
                    [_with_enrolled_threshold(mode, clustering, t) for t in thresholds],
                    [
                        (
                            steps["dev"],
                            recordings["dev"][1],
                            clusterers["dev", n],
                            [e.name for e in known["dev", n]],
                        )
                        for n in with_enrolment
                    ],
                    hop_s,
                    config.enrolment.max_false_acceptance,
                )
            for n in config.enrolment.n_enrolled:
                setting = {
                    "method": method,
                    "window_s": window_s,
                    "mode": mode,
                    "n_enrolled": n,
                } | _setting(mode, clustering)
                setting["enrolled_threshold"] = (
                    clustering if mode == "online" else as_delayed(clustering)
                ).enrolled_threshold
                for group, (_, group_recordings) in recordings.items():
                    rows.append(
                        {"group": group}
                        | setting
                        | _score_named(
                            steps[group],
                            group_recordings,
                            clusterers[group, n],
                            clustering,
                            [e.name for e in known[group, n]],
                            hop_s,
                        )
                    )
                print(
                    f"{method:5s} {window_s:4.2f} s {mode:8s} {n:2d} enrolled: "
                    f"dev DER {rows[-2]['der']:.3f}, eval DER {rows[-1]['der']:.3f}, "
                    f"identified {rows[-1]['identification_accuracy']:.3f}, "
                    f"falsely accepted {rows[-1]['false_acceptance']:.3f}",
                    flush=True,
                )
        tuned[method, window_s] = clustering
    return pd.DataFrame(rows), tuned


def save_enrolment_result(
    table: pd.DataFrame, tuned: _Tuned, config: ExperimentConfig
) -> None:
    """Writes the table and, if the run's saved model uses an evaluated method
    and window, their tuned enrolled thresholds into the model, for the live
    demo."""
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / ENROLMENT_FILE, index=False)
    path = output_dir / MODEL_FILE
    if not path.is_file():
        return
    model = load_model(output_dir)
    embedding = model.embedder.config
    clustering = tuned.get((embedding.method, embedding.window_s))
    if clustering is None:
        print(
            f"{MODEL_FILE} uses {embedding.method} at {embedding.window_s} s, "
            "which was not evaluated; its enrolled thresholds stay unset"
        )
        return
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
