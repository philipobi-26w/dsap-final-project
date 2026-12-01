"""Configs and the data structures passed between the pipeline stages.

Every stage imports its inputs and outputs from here, so this file is the
whole interface of the pipeline. The data flow, as ``stage: input -> output``:

File identification (``experiment.run_experiment``)
    data.build_split            DataConfig -> Split of Utterances
    features.extract_files      Utterances, FeatureConfig
                                -> FileFeatures(Utterance, FrameFeatures)
    experiment.fit_pipeline     train FileFeatures -> FittedPipeline of
      vad.fit_vad                 FrameFeatures, VadConfig -> VadThresholds
      StandardScaler              z-score of the voiced training frames
      SpeakerClassifier.fit       KnnConfig | GmmConfig
    experiment.predict          FittedPipeline, test FileFeatures
                                -> Predictions(FilePrediction, ...)
    evaluation.score            Predictions -> Scores
                                => ExperimentResult

Conversations (``experiment.run_conversation_experiment``)
    conversations.build_conversations
                                test Utterances, ConversationConfig
                                -> Conversation(Segment, ...)
    conversations.extract_conversations
                                Conversations, FeatureConfig
                                -> ConversationFeatures
    conversations.frame_truth   Conversation -> FrameTruth
    experiment.score_conversation
                                FittedPipeline, ConversationFeatures
                                -> ScoredConversation
    segmentation.tune_decoders  CV ScoredConversations, SegmentationConfig
                                -> DecoderParams
    segmentation.decode         ScoredConversation, Decoder, DecoderParams
                                -> ConversationPrediction
    evaluation.score_segmentation
                                ConversationPredictions -> SegmentationScores
                                => ConversationResult

``ExperimentConfig`` composes all stage configs.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple, Protocol, Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

# --- data: corpus, speakers, split --------------------------------------------

type Mic = Literal["mic1", "mic2"]


@dataclass(frozen=True)
class DataConfig:
    root: Path = Path("data/VCTK-Corpus-0.92")
    mic: Mic = "mic2"
    n_speakers: int = 10
    # Explicit speaker IDs override the seeded gender-balanced draw.
    speakers: tuple[str, ...] | None = None
    files_per_speaker: int | None = None
    test_fraction: float = 0.2
    seed: int = 0


@dataclass(frozen=True)
class Speaker:
    speaker_id: str
    gender: str
    accent: str


@dataclass(frozen=True)
class Utterance:
    speaker: str
    utterance_id: str
    path: Path
    # Read by several speakers (Rainbow Passage, elicitation paragraph).
    shared_text: bool


@dataclass(frozen=True)
class Split:
    train: tuple[Utterance, ...]
    test: tuple[Utterance, ...]


# --- features: per-frame MFCC, pitch, ZCR, energy -----------------------------


@dataclass(frozen=True)
class FeatureConfig:
    # 16 kHz and a 10 ms hop instead of MathWorks' 48 kHz / 5 ms: speech energy
    # sits well below 8 kHz, and a quarter of the frames keeps KNN tractable.
    sample_rate: int = 16_000
    frame_length_s: float = 0.030
    hop_s: float = 0.010
    n_mfcc: int = 13

    @property
    def frame_length(self) -> int:
        return round(self.frame_length_s * self.sample_rate)

    @property
    def hop_length(self) -> int:
        return round(self.hop_s * self.sample_rate)


@dataclass(frozen=True)
class FrameFeatures:
    mfcc: NDArray[np.float64]  # (n_frames, n_mfcc)
    pitch: NDArray[np.float64]  # (n_frames,), NaN on unvoiced frames
    zcr: NDArray[np.float64]  # (n_frames,), crossings per sample
    energy: NDArray[np.float64]  # (n_frames,), sum of squared windowed samples

    @property
    def n_frames(self) -> int:
        return len(self.pitch)


@dataclass(frozen=True)
class FileFeatures:
    utterance: Utterance
    frames: FrameFeatures


# --- vad: voiced-frame selection ----------------------------------------------


@dataclass(frozen=True)
class VadConfig:
    # MATLAB's absolute energy threshold (0.005) depends on its signal scaling
    # and frame length, so the threshold is a quantile of the training frames.
    energy_quantile: float = 0.25
    # ZCR is crossings per sample, independent of scale, so 0.2 carries over.
    max_zcr: float = 0.2


@dataclass(frozen=True)
class VadThresholds:
    min_energy: float
    max_zcr: float
    # Stands in for missing pitch when a file has no voiced frames at all.
    fallback_pitch: float


# --- classifiers: frame scores per speaker ------------------------------------

type ClassifierName = Literal["knn", "gmm"]
CLASSIFIERS: tuple[ClassifierName, ...] = ("knn", "gmm")


@dataclass(frozen=True)
class KnnConfig:
    n_neighbors: int = 5


@dataclass(frozen=True)
class GmmConfig:
    n_components: int = 32
    covariance_type: Literal["full", "tied", "diag", "spherical"] = "diag"
    seed: int = 0


class SpeakerClassifier(Protocol):
    """What the pipeline needs from a classifier (KnnClassifier, GmmClassifier).
    Feature matrices are (n_frames, n_features), scores (n_frames, n_speakers)
    with columns in the order of ``classes``."""

    classes: NDArray[np.str_]

    def fit(
        self, features: NDArray[np.float64], speakers: NDArray[np.str_]
    ) -> Self: ...

    def frame_scores(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """Summed over a file's frames, these give its decision."""
        ...

    def frame_log_posteriors(
        self, features: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.str_]: ...


@dataclass(frozen=True)
class FittedPipeline:
    """Everything learned from the training files."""

    thresholds: VadThresholds
    scaler: StandardScaler
    classifier: SpeakerClassifier


# --- evaluation: file identification ------------------------------------------


@dataclass(frozen=True)
class FilePrediction:
    utterance: Utterance
    predicted: str
    n_frames: int


@dataclass(frozen=True)
class Predictions:
    frame_true: NDArray[np.str_]
    frame_predicted: NDArray[np.str_]
    files: tuple[FilePrediction, ...]


@dataclass(frozen=True)
class Scores:
    frame_accuracy: float
    file_accuracy: float
    # Rows are true speakers, columns predicted speakers.
    frame_confusion: pd.DataFrame
    file_confusion: pd.DataFrame
    file_predictions: pd.DataFrame


@dataclass(frozen=True)
class SubsetSize:
    n_speakers: int
    n_train_files: int
    n_test_files: int
    files_per_speaker: float
    seconds_per_file: float  # approximated as frames x hop


# --- conversations: synthetic multi-speaker recordings ------------------------


@dataclass(frozen=True)
class ConversationConfig:
    n_conversations: int = 10
    speakers_per_conversation: int = 3
    n_turns: int = 16
    # A turn is 1..max consecutive utterances of one speaker (~3 s each).
    max_utterances_per_turn: int = 3
    # Silence between any two utterances, drawn uniformly from this range.
    pause_s: tuple[float, float] = (0.1, 0.8)
    seed: int = 0


@dataclass(frozen=True)
class Segment:
    utterance: Utterance
    start_s: float
    end_s: float
    turn: int


@dataclass(frozen=True)
class Conversation:
    conversation_id: str
    segments: tuple[Segment, ...]
    duration_s: float


@dataclass(frozen=True)
class ConversationFeatures:
    conversation: Conversation
    frames: FrameFeatures


class FrameTruth(NamedTuple):
    speaker: NDArray[np.str_]  # (n_frames,), "" in pauses
    turn: NDArray[np.int_]  # (n_frames,), -1 in pauses


# --- segmentation: who speaks when --------------------------------------------

type Decoder = Literal["frame", "window", "hmm"]
DECODERS: tuple[Decoder, ...] = ("frame", "window", "hmm")


@dataclass(frozen=True)
class SegmentationConfig:
    # Candidates tried by CV on training conversations; the best one is kept,
    # and ties go to the earlier, i.e. less smoothing, candidate.
    window_s: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
    acoustic_scale: tuple[float, ...] = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02)


@dataclass(frozen=True)
class DecoderParams:
    window_frames: int
    acoustic_scale: float
    self_loop: float


@dataclass(frozen=True)
class ScoredConversation:
    """Classifier output on the voiced frames of one conversation."""

    conversation: Conversation
    classes: NDArray[np.str_]
    frame_scores: NDArray[np.float64]  # (n_voiced, n_speakers), as decide_file uses
    log_posteriors: NDArray[np.float64]  # (n_voiced, n_speakers)
    truth: FrameTruth  # restricted to the voiced frames


# --- evaluation: conversations ------------------------------------------------


@dataclass(frozen=True)
class ConversationPrediction:
    """Decoded labels for the voiced frames of one conversation."""

    conversation_id: str
    true: NDArray[np.str_]  # "" where the frame lies in a pause
    predicted: NDArray[np.str_]
    turn: NDArray[np.int_]  # -1 where the frame lies in a pause


@dataclass(frozen=True)
class SegmentationScores:
    # Over voiced frames that lie inside a turn.
    frame_accuracy: float
    # A turn counts as correct when most of its frames carry its speaker.
    turn_accuracy: float
    # Predicted speaker changes per true change; 1 means no fragmentation.
    change_ratio: float
    frame_confusion: pd.DataFrame


# --- experiment: composition and results --------------------------------------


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
