"""Compose the stages: split, features, VAD, normalisation, classifier, scores.

``run_experiment`` identifies the speaker of single files; ``run_conversation_
experiment`` labels who speaks when in synthetic conversations."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from speakerid.classifiers import (
    GmmClassifier,
    GmmConfig,
    KnnClassifier,
    KnnConfig,
    SpeakerClassifier,
    decide_file,
)
from speakerid.conversations import (
    ConversationConfig,
    ConversationFeatures,
    FrameTruth,
    build_conversations,
    conversation_table,
    extract_conversations,
    frame_truth,
)
from speakerid.data import DataConfig, Split, build_split, save_split
from speakerid.evaluation import (
    FilePrediction,
    Predictions,
    Scores,
    SegmentationScores,
    fold_table,
    score,
    score_segmentation,
)
from speakerid.features import FeatureConfig, FileFeatures, extract_files
from speakerid.segmentation import (
    DECODERS,
    Decoder,
    DecoderParams,
    ScoredConversation,
    SegmentationConfig,
    decode,
    tune_decoders,
)
from speakerid.vad import (
    VadConfig,
    VadThresholds,
    fit_vad,
    select_voiced,
    stack_features,
    voiced_mask,
)

type ClassifierName = Literal["knn", "gmm"]
CLASSIFIERS: tuple[ClassifierName, ...] = ("knn", "gmm")


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig = DataConfig()
    features: FeatureConfig = FeatureConfig()
    vad: VadConfig = VadConfig()
    knn: KnnConfig = KnnConfig()
    gmm: GmmConfig = GmmConfig()
    conversations: ConversationConfig = ConversationConfig()
    segmentation: SegmentationConfig = SegmentationConfig()
    cv_folds: int = 5
    output_dir: Path = Path("data/runs/default")
    cache_dir: Path | None = Path("data/cache")


@dataclass(frozen=True)
class FittedPipeline:
    thresholds: VadThresholds
    scaler: StandardScaler
    classifier: SpeakerClassifier


@dataclass(frozen=True)
class SubsetSize:
    n_speakers: int
    n_train_files: int
    n_test_files: int
    files_per_speaker: float
    seconds_per_file: float  # approximated as frames x hop


@dataclass(frozen=True)
class ExperimentResult:
    config: ExperimentConfig
    split: Split
    subset: SubsetSize
    cv: dict[ClassifierName, tuple[Scores, ...]]
    test: dict[ClassifierName, Scores]


@dataclass(frozen=True)
class ConversationResult:
    config: ExperimentConfig
    split: Split
    decoder_params: dict[ClassifierName, DecoderParams]
    test: dict[ClassifierName, dict[Decoder, SegmentationScores]]


def make_classifier(
    name: ClassifierName, config: ExperimentConfig
) -> SpeakerClassifier:
    match name:
        case "knn":
            return KnnClassifier(config.knn)
        case "gmm":
            return GmmClassifier(config.gmm)


def _speaker_labels(
    files: Sequence[FileFeatures], matrices: Sequence[NDArray[np.float64]]
) -> NDArray[np.str_]:
    return np.concatenate(
        [
            np.full(len(x), f.utterance.speaker)
            for f, x in zip(files, matrices, strict=True)
        ]
    )


def fit_pipeline(
    train: Sequence[FileFeatures],
    classifier: SpeakerClassifier,
    vad_config: VadConfig,
) -> FittedPipeline:
    # VAD thresholds, normaliser and classifier all learn from training files only.
    thresholds = fit_vad([f.frames for f in train], vad_config)
    matrices = [select_voiced(f.frames, thresholds) for f in train]
    scaler = StandardScaler().fit(np.vstack(matrices))
    classifier.fit(
        scaler.transform(np.vstack(matrices)), _speaker_labels(train, matrices)
    )
    return FittedPipeline(thresholds=thresholds, scaler=scaler, classifier=classifier)


def predict(pipeline: FittedPipeline, files: Sequence[FileFeatures]) -> Predictions:
    matrices = [
        pipeline.scaler.transform(select_voiced(f.frames, pipeline.thresholds))
        for f in files
    ]
    classifier = pipeline.classifier
    # Score all frames in one call (batched KNN queries), then cut per file.
    frame_scores = classifier.frame_scores(np.vstack(matrices))
    bounds = np.cumsum([0, *(len(x) for x in matrices)])
    file_predictions = tuple(
        FilePrediction(
            utterance=f.utterance,
            predicted=decide_file(frame_scores[start:stop], classifier.classes),
            n_frames=int(stop - start),
        )
        for f, start, stop in zip(files, bounds[:-1], bounds[1:], strict=True)
    )
    return Predictions(
        frame_true=_speaker_labels(files, matrices),
        frame_predicted=classifier.classes[np.argmax(frame_scores, axis=1)],
        files=file_predictions,
    )


def cv_folds(
    train: Sequence[FileFeatures], config: ExperimentConfig
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    # Folds over whole training files; the test set is never touched here.
    speakers = [f.utterance.speaker for f in train]
    folds = StratifiedKFold(
        n_splits=config.cv_folds, shuffle=True, random_state=config.data.seed
    )
    return list(folds.split(np.zeros(len(train)), speakers))


def cross_validate(
    train: Sequence[FileFeatures], name: ClassifierName, config: ExperimentConfig
) -> tuple[Scores, ...]:
    labels = sorted({f.utterance.speaker for f in train})
    scores = []
    for fit_index, val_index in cv_folds(train, config):
        pipeline = fit_pipeline(
            [train[i] for i in fit_index], make_classifier(name, config), config.vad
        )
        predictions = predict(pipeline, [train[i] for i in val_index])
        scores.append(score(predictions, labels))
    return tuple(scores)


def subset_size(
    split: Split, files: Sequence[FileFeatures], config: FeatureConfig
) -> SubsetSize:
    n_speakers = len({u.speaker for u in split.train})
    n_files = len(split.train) + len(split.test)
    return SubsetSize(
        n_speakers=n_speakers,
        n_train_files=len(split.train),
        n_test_files=len(split.test),
        files_per_speaker=n_files / n_speakers,
        seconds_per_file=float(
            np.mean([f.frames.n_frames for f in files]) * config.hop_s
        ),
    )


def run_experiment(
    config: ExperimentConfig,
    *,
    classifiers: Sequence[ClassifierName] = CLASSIFIERS,
) -> ExperimentResult:
    split = build_split(config.data)
    save_split(split, config.output_dir / "split.csv")
    train = extract_files(split.train, config.features, cache_dir=config.cache_dir)
    test = extract_files(split.test, config.features, cache_dir=config.cache_dir)
    labels = sorted({u.speaker for u in split.train})

    cv: dict[ClassifierName, tuple[Scores, ...]] = {}
    test_scores: dict[ClassifierName, Scores] = {}
    for name in classifiers:
        if config.cv_folds > 1:
            cv[name] = cross_validate(train, name, config)
        pipeline = fit_pipeline(train, make_classifier(name, config), config.vad)
        test_scores[name] = score(predict(pipeline, test), labels)

    return ExperimentResult(
        config=config,
        split=split,
        subset=subset_size(split, train + test, config.features),
        cv=cv,
        test=test_scores,
    )


def summary_table(result: ExperimentResult) -> pd.DataFrame:
    rows = {}
    for name, test in result.test.items():
        row = {
            "test_frame_accuracy": test.frame_accuracy,
            "test_file_accuracy": test.file_accuracy,
        }
        if name in result.cv:
            folds = fold_table(result.cv[name])
            row |= {
                "cv_frame_accuracy": folds["frame_accuracy"].mean(),
                "cv_frame_accuracy_std": folds["frame_accuracy"].std(),
                "cv_file_accuracy": folds["file_accuracy"].mean(),
            }
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("classifier")


def save_result(result: ExperimentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_table(result).to_csv(output_dir / "summary.csv")
    for name, test in result.test.items():
        test.file_predictions.to_csv(output_dir / f"test_files_{name}.csv", index=False)
        test.frame_confusion.to_csv(output_dir / f"test_frame_confusion_{name}.csv")
        test.file_confusion.to_csv(output_dir / f"test_file_confusion_{name}.csv")


def score_conversation(
    pipeline: FittedPipeline, features: ConversationFeatures, *, hop_s: float
) -> ScoredConversation:
    mask = voiced_mask(features.frames, pipeline.thresholds)
    matrix = pipeline.scaler.transform(stack_features(features.frames, mask))
    truth = frame_truth(features.conversation, features.frames.n_frames, hop_s)
    classifier = pipeline.classifier
    return ScoredConversation(
        conversation=features.conversation,
        classes=classifier.classes,
        frame_scores=classifier.frame_scores(matrix),
        log_posteriors=classifier.frame_log_posteriors(matrix),
        truth=FrameTruth(speaker=truth.speaker[mask], turn=truth.turn[mask]),
    )


def _conversation_features(
    files: Sequence[FileFeatures], config: ExperimentConfig
) -> tuple[ConversationFeatures, ...]:
    conversations = build_conversations(
        [f.utterance for f in files], config.conversations
    )
    return extract_conversations(
        conversations, config.features, cache_dir=config.cache_dir
    )


def run_conversation_experiment(
    config: ExperimentConfig,
    *,
    classifiers: Sequence[ClassifierName] = CLASSIFIERS,
) -> ConversationResult:
    if config.cv_folds < 2:
        msg = "the decoders are tuned by CV, so cv_folds must be at least 2"
        raise ValueError(msg)
    split = build_split(config.data)
    save_split(split, config.output_dir / "split.csv")
    train = extract_files(split.train, config.features, cache_dir=config.cache_dir)
    test = extract_files(split.test, config.features, cache_dir=config.cache_dir)
    labels = sorted({u.speaker for u in split.train})
    hop_s = config.features.hop_s

    # Tuning conversations come from each fold's validation files, so the fold
    # classifier never scores audio it was trained on. They are shared by all
    # classifiers.
    folds = cv_folds(train, config)
    fold_conversations = [
        _conversation_features([train[i] for i in val_index], config)
        for _, val_index in folds
    ]
    test_conversations = _conversation_features(test, config)
    conversation_table([c.conversation for c in test_conversations]).to_csv(
        config.output_dir / "test_conversations.csv", index=False
    )

    params: dict[ClassifierName, DecoderParams] = {}
    scores: dict[ClassifierName, dict[Decoder, SegmentationScores]] = {}
    for name in classifiers:
        tuning: list[ScoredConversation] = []
        for (fit_index, _), conversations in zip(
            folds, fold_conversations, strict=True
        ):
            pipeline = fit_pipeline(
                [train[i] for i in fit_index], make_classifier(name, config), config.vad
            )
            tuning.extend(
                score_conversation(pipeline, c, hop_s=hop_s) for c in conversations
            )
        params[name] = tune_decoders(tuning, config.segmentation, hop_s=hop_s)

        pipeline = fit_pipeline(train, make_classifier(name, config), config.vad)
        scored = [
            score_conversation(pipeline, c, hop_s=hop_s) for c in test_conversations
        ]
        scores[name] = {
            decoder: score_segmentation(
                [decode(s, decoder, params[name]) for s in scored], labels
            )
            for decoder in DECODERS
        }

    return ConversationResult(
        config=config, split=split, decoder_params=params, test=scores
    )


def conversation_summary_table(result: ConversationResult) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "classifier": name,
                "decoder": decoder,
                "frame_accuracy": s.frame_accuracy,
                "turn_accuracy": s.turn_accuracy,
                "change_ratio": s.change_ratio,
            }
            for name, by_decoder in result.test.items()
            for decoder, s in by_decoder.items()
        ]
    ).set_index(["classifier", "decoder"])


def decoder_params_table(result: ConversationResult) -> pd.DataFrame:
    hop_s = result.config.features.hop_s
    return pd.DataFrame.from_dict(
        {
            name: {
                "window_frames": p.window_frames,
                "window_s": p.window_frames * hop_s,
                "acoustic_scale": p.acoustic_scale,
                "self_loop": p.self_loop,
            }
            for name, p in result.decoder_params.items()
        },
        orient="index",
    ).rename_axis("classifier")


def save_conversation_result(result: ConversationResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    conversation_summary_table(result).to_csv(output_dir / "conversation_summary.csv")
    decoder_params_table(result).to_csv(output_dir / "decoder_params.csv")
    for name, by_decoder in result.test.items():
        for decoder, s in by_decoder.items():
            s.frame_confusion.to_csv(
                output_dir / f"test_conversation_confusion_{name}_{decoder}.csv"
            )
