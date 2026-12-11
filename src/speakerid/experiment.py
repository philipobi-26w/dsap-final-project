"""Compose the stages: pretrain on the background speakers, tune on dev
conversations, report the DER on eval conversations, and save the best setting
for the live demo."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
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
from speakerid.diarization import cluster_offline, cluster_online, cluster_spectral
from speakerid.embedding import fit_embedder, fit_ubm, voiced_frames
from speakerid.evaluation import frame_labels, score_diarization, total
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


def _clusterer(
    mode: Mode, embedder: Embedder
) -> Callable[[Sequence[Step], ClusteringConfig], list[int | None]]:
    similarity = embedder.similarity
    if mode == "online":
        return lambda steps, config: cluster_online(
            steps, config, similarity=similarity
        )
    embedding = embedder.config
    shift = round((embedding.window_s - embedding.step_s) / (2 * embedding.step_s))
    cluster = cluster_offline if mode == "offline" else cluster_spectral
    return lambda steps, config: cluster(
        steps, config, similarity=similarity, centre_shift=shift
    )


def _thresholds(
    mode: Mode, method: EmbeddingMethod, tuning: TuningConfig
) -> tuple[float, ...]:
    # Spectral clustering's threshold is a percentile whatever the scoring.
    if method == "plda" and mode != "spectral":
        return tuning.plda_thresholds
    return tuning.thresholds


def _score(
    steps: list[list[Step]],
    recordings: _Recordings,
    cluster: Callable[[Sequence[Step], ClusteringConfig], list[int | None]],
    clustering: ClusteringConfig,
    hop_s: float,
) -> list[DiarizationScores]:
    return [
        score_diarization(
            truth, frame_labels(s, cluster(s, clustering), len(truth), hop_s)
        )
        for s, truth in zip(steps, recordings.truth, strict=True)
    ]


def _with_threshold(
    clustering: ClusteringConfig, mode: Mode, threshold: float
) -> ClusteringConfig:
    if mode == "online":
        return replace(clustering, online_threshold=threshold)
    if mode == "offline":
        return replace(clustering, offline_threshold=threshold)
    return replace(clustering, spectral_threshold=threshold)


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


def run_diarization(config: ExperimentConfig) -> DiarizationResult:
    groups = split_speakers(config.data)
    print(
        f"{len(groups.background)} background, {len(groups.dev)} dev, "
        f"{len(groups.eval)} eval speakers",
        flush=True,
    )
    background = load_background(config, groups)
    dev = _recordings(groups.dev, config)
    eval_ = _recordings(groups.eval, config)
    hop_s = config.features.hop_s

    ubm: GaussianMixture | None = None
    if {"ubm", "plda"} & set(config.tuning.methods):
        print("fitting the UBM", flush=True)
        ubm = fit_ubm(background, config.embedding, hop_s=hop_s)

    dev_rows, eval_rows = [], []
    best: tuple[float, DiarizerModel] | None = None
    for method in config.tuning.methods:
        for window_s in config.tuning.window_s:
            embedding = replace(config.embedding, method=method, window_s=window_s)
            embedder = fit_embedder(background, embedding, hop_s=hop_s, ubm=ubm)
            dev_steps = _steps(dev, embedder, config)
            eval_steps = _steps(eval_, embedder, config)
            clustering = config.clustering
            for mode in MODES:
                cluster = _clusterer(mode, embedder)
                # Ties keep the first, i.e. lowest, threshold.
                tuned = min(
                    (
                        (
                            total(
                                _score(
                                    dev_steps,
                                    dev,
                                    cluster,
                                    _with_threshold(clustering, mode, t),
                                    hop_s,
                                )
                            ).der,
                            t,
                        )
                        for t in _thresholds(mode, method, config.tuning)
                    ),
                    key=lambda pair: pair[0],
                )
                clustering = _with_threshold(clustering, mode, tuned[1])
                setting = {
                    "method": method,
                    "window_s": window_s,
                    "mode": mode,
                    "threshold": tuned[1],
                }
                dev_rows.append(
                    setting | _row(_score(dev_steps, dev, cluster, clustering, hop_s))
                )
                eval_rows.append(
                    setting
                    | _row(_score(eval_steps, eval_, cluster, clustering, hop_s))
                )
                print(
                    f"{method:5s} {window_s:4.2f} s {mode:8s} "
                    f"threshold {tuned[1]:5.2f}: dev DER {dev_rows[-1]['der']:.3f}, "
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
