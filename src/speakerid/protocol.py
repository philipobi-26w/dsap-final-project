"""Configs and the data structures passed between the pipeline stages.

Every stage imports its inputs and outputs from here, so this file is the
whole interface of the pipeline. The data flow, as ``stage: input -> output``:

Pretraining (``experiment.load_background`` and ``run_diarization``)
    data.split_speakers         DataConfig -> SpeakerGroups
                                (background: VCTK and/or LibriSpeech)
    data.list_background        background speakers -> Utterances
    features.extract_files      Utterances, FeatureConfig -> FrameFeatures per file
    embedding.voiced_frames     FrameFeatures, speaker, VadConfig -> VoicedFrames
    embedding.fit_ubm           VoicedFrames, EmbeddingConfig -> UBM ("ubm", "plda")
    embedding.fit_embedder      VoicedFrames, EmbeddingConfig -> Embedder
                                (PLDA via speechbrain for "plda")
                                => DiarizerModel (+ tuned ClusteringConfig)

Streaming (``streaming.Diarizer``; the live demo and the evaluation share it)
    features.StreamingFeatures  audio blocks -> FrameFeatures (causal chunks)
    vad.Vad                     FrameFeatures -> VadMasks (speech, voiced)
    streaming.StepEmbedder      FrameFeatures, Embedder -> Steps
                                (one embedding per step over a sliding window,
                                restarted at changes found by change.ChangeDetector)
    diarization.OnlineClusterer Step embeddings, Similarity -> speaker indices
                                (NamingClusterer: enrolled ones named, first)
    diarization.to_spans        Steps, labels -> Spans ("Speaker 1", ...)

Evaluation (``experiment.run_diarization``)
    conversations.build_conversations
                                dev/eval Utterances, ConversationConfig
                                -> Conversations
    conversations.stream_conversations
                                Conversations, FeatureConfig -> FrameFeatures
    streaming.embed_steps       FrameFeatures, DiarizerModel parts -> Steps
    conversations.frame_truth   Conversation -> true speaker per frame
    diarization.cluster_online | cluster_delayed | cluster_offline | cluster_spectral
                                Steps, ClusteringConfig, Similarity -> labels
    evaluation.score_diarization
                                labels, Steps, truth -> DiarizationScores
                                => DiarizationResult

Enrolment (``enrolment``; ``experiment.run_enrolment`` measures it)
    enrolment.held_out_utterances
                                Utterances, Conversations -> unused Utterances
    enrolment.enrol_steps       name, Steps -> EnrolledSpeaker
    enrolment.load_enrolled     run folder WAVs, DiarizerModel -> EnrolledSpeakers
    evaluation.score_enrolment  labels, truth, enrolled names -> EnrolmentScores

``ExperimentConfig`` composes all stage configs.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple, Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray

# --- data: corpus and speaker groups ------------------------------------------

type Mic = Literal["mic1", "mic2"]
# Where the background (pretraining) speakers come from. Dev and eval
# conversations are always VCTK.
type BackgroundCorpus = Literal["vctk", "librispeech", "both"]


@dataclass(frozen=True)
class DataConfig:
    root: Path = Path("data/VCTK-Corpus-0.92")
    mic: Mic = "mic2"
    # Dev and eval speakers are drawn gender-balanced from VCTK; every other
    # usable speaker is a background speaker, used only for pretraining.
    n_dev_speakers: int = 12
    n_eval_speakers: int = 12
    background_files_per_speaker: int = 100
    # LibriSpeech train-clean-100 adds 251 speakers with several recording
    # sessions each; its utterances are ~12 s, four times VCTK's.
    background: BackgroundCorpus = "vctk"
    librispeech_root: Path = Path("data/LibriSpeech")
    librispeech_files_per_speaker: int = 12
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


@dataclass(frozen=True)
class SpeakerGroups:
    background: tuple[str, ...]
    dev: tuple[str, ...]
    eval: tuple[str, ...]


# --- features: per-frame MFCC, pitch, ZCR, energy -----------------------------


@dataclass(frozen=True)
class FeatureConfig:
    # 16 kHz and a 10 ms hop instead of MathWorks' 48 kHz / 5 ms: speech energy
    # sits well below 8 kHz, and fewer frames keep streaming cheap.
    sample_rate: int = 16_000
    frame_length_s: float = 0.030
    hop_s: float = 0.010
    # 20 MFCCs from 40 mel bands, the usual speaker-recognition setup, instead
    # of MathWorks' 13 (an ASR setup): the higher coefficients describe the
    # vocal tract's fine spectral detail.
    n_mfcc: int = 20
    n_mels: int = 40
    # 0: MFCCs only, 1: + delta, 2: + delta and delta-delta.
    delta_order: int = 2

    @property
    def frame_length(self) -> int:
        return round(self.frame_length_s * self.sample_rate)

    @property
    def hop_length(self) -> int:
        return round(self.hop_s * self.sample_rate)

    @property
    def n_cepstra(self) -> int:
        return self.n_mfcc * (self.delta_order + 1)


@dataclass(frozen=True)
class FrameFeatures:
    mfcc: NDArray[np.float64]  # (n_frames, n_cepstra): MFCCs, then their deltas
    pitch: NDArray[np.float64]  # (n_frames,), Hz, NaN on unvoiced frames
    pitch_delta: NDArray[np.float64]  # (n_frames,), semitones per frame
    voicing: NDArray[np.float64]  # (n_frames,), pYIN's voicing probability
    zcr: NDArray[np.float64]  # (n_frames,), crossings per sample
    energy: NDArray[np.float64]  # (n_frames,), sum of squared windowed samples

    @property
    def n_frames(self) -> int:
        return len(self.pitch)


# --- vad: speech and voiced frames -------------------------------------------


@dataclass(frozen=True)
class VadConfig:
    # A frame needs this much energy above the running noise floor. The floor
    # is relative, so the VAD survives a different microphone gain.
    margin_db: float = 12.0
    floor_quantile: float = 0.05
    history_s: float = 20.0
    # ZCR is crossings per sample, independent of scale (MathWorks' 0.2).
    max_zcr: float = 0.2


class VadMasks(NamedTuple):
    # Loud enough to count as speech: decides speech vs silence on the timeline.
    speech: NDArray[np.bool_]
    # Pitched and not noise-like: the frames that are embedded.
    voiced: NDArray[np.bool_]


@dataclass(frozen=True)
class VoicedFrames:
    """The voiced frames of one background file, as rows of
    ``vad.stack_features``: MFCCs and deltas, pitch in semitones, its delta and
    the voicing probability."""

    speaker: str
    features: NDArray[np.float64]  # (n_voiced, n_cepstra + 3)
    index: NDArray[np.intp]  # (n_voiced,), frame index within the file


# --- embedding: one vector per window of voiced frames ------------------------

type EmbeddingMethod = Literal["stats", "lda", "ubm", "plda"]
EMBEDDING_METHODS: tuple[EmbeddingMethod, ...] = ("stats", "lda", "ubm", "plda")


@dataclass(frozen=True)
class EmbeddingConfig:
    # stats: mean and std of the frames, no speaker-discriminative training.
    # lda: the same statistics, projected by LDA fitted on background speakers.
    # ubm: MAP-adapted UBM mean supervector, projected by LDA.
    # plda: the ubm embedding, scored by PLDA log-likelihood ratios instead of
    # cosine similarity.
    method: EmbeddingMethod = "lda"
    window_s: float = 1.5
    step_s: float = 0.25
    # Weight, in seconds of speech, of the background mean in the running
    # session mean that is subtracted from every frame (channel normalisation).
    # Off by default: on single-channel VCTK it only costs accuracy (it shifts
    # frames away from the UBM). Worth trying on real microphone recordings.
    cmn_prior_s: float | None = None
    # Feature warping (Pelecanos & Sridharan 2001): each feature mapped to a
    # standard normal by its rank among the last warp_s seconds of voiced
    # frames, in pretraining (per file) and streaming (per session). An
    # alternative to CMN that also removes channel gain and spread; off by
    # default.
    warp_s: float | None = None
    # BIC speaker-change detection on the voiced frames of the last
    # change_history_s seconds: after a change, the window restarts at the
    # change point. The penalty weighs the BIC's parameter cost (higher, fewer
    # changes); None turns detection off. Off by default: on the dev
    # conversations it found mostly false changes, about 1 s late, and raised
    # the online DER.
    change_penalty: float | None = None
    change_history_s: float = 2.0
    ubm_components: int = 64
    relevance: float = 16.0
    seed: int = 0


class Embedder(Protocol):
    """What the streaming stage needs from a fitted embedding model."""

    config: EmbeddingConfig

    def normalise(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """Background z-score of (n_frames, n_features) stacked frame rows."""
        ...

    def embed(self, window: NDArray[np.float64]) -> NDArray[np.float64]:
        """Unit-length embedding of one window of normalised voiced frames."""
        ...

    def similarity(
        self, a: NDArray[np.float64], b: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """(n, m) same-speaker scores of (n, d) against (m, d) embeddings:
        cosine similarity, or the PLDA log-likelihood ratio."""
        ...


# --- streaming: steps of the sliding window -----------------------------------


@dataclass(frozen=True)
class Step:
    start_s: float
    end_s: float
    speech: bool
    # None in silence, or when the window holds too few voiced frames.
    embedding: NDArray[np.float64] | None


@dataclass(frozen=True)
class Span:
    start_s: float
    end_s: float
    speaker: str


# --- diarization: who is who -------------------------------------------------

# Embedder.similarity, handed to the clusterers.
type Similarity = Callable[
    [NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]
]

type Mode = Literal["online", "delayed", "offline", "spectral"]
MODES: tuple[Mode, ...] = ("online", "delayed", "offline", "spectral")


@dataclass(frozen=True)
class ClusteringConfig:
    # Similarity (cosine, or PLDA log-likelihood ratio) below which a window
    # opens a new speaker (online), and the merge threshold of the
    # agglomerative re-clustering (offline).
    online_threshold: float = 0.5
    offline_threshold: float = 0.5
    # Spectral clustering keeps this upper fraction of each row's affinities
    # (p-percentile) and picks the number of speakers from the eigengap.
    spectral_threshold: float = 0.95
    # Consecutive dissimilar steps needed before a new speaker is created.
    confirm_steps: int = 2
    # Merge two online speakers once their centroids reach online_threshold.
    merge_speakers: bool = True
    # Similarity between a speaker's centroid and an enrolment needed to name
    # the speaker after the enrolled one (tuned by evaluate-enrolment; None:
    # enrolled speakers cannot be named).
    enrolled_threshold: float | None = None
    # The delayed mode runs the online clusterer with its own tuned settings
    # and labels each step with the newest decision up to delay_s later, i.e.
    # with a fixed latency of delay_s.
    delay_s: float = 0.5
    delayed_threshold: float = 0.5
    delayed_confirm_steps: int = 2
    delayed_merge_speakers: bool = True
    delayed_enrolled_threshold: float | None = None


@dataclass(frozen=True)
class EnrolledSpeaker:
    """A known voice: the sum of its step embeddings from an enrolment
    recording. Names the online speaker whose centroid resembles it."""

    name: str
    embedding_sum: NDArray[np.float64]
    n_steps: int


@dataclass(frozen=True)
class DiarizerModel:
    """Everything the live demo needs; ``experiment`` fits and saves it."""

    features: FeatureConfig
    vad: VadConfig
    embedder: Embedder
    clustering: ClusteringConfig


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


# --- evaluation: diarization error rate ---------------------------------------


@dataclass(frozen=True)
class DiarizationScores:
    """Frame counts of one or more conversations; sum them to aggregate."""

    speech: int
    missed: int
    false_alarm: int
    confusion: int
    true_speakers: int
    predicted_speakers: int

    @property
    def der(self) -> float:
        return (self.missed + self.false_alarm + self.confusion) / max(self.speech, 1)


@dataclass(frozen=True)
class TuningConfig:
    # Grid searched on dev conversations for every method and window length.
    methods: tuple[EmbeddingMethod, ...] = EMBEDDING_METHODS
    window_s: tuple[float, ...] = (0.75, 1.5, 3.0)
    thresholds: tuple[float, ...] = tuple(i / 20 for i in range(20))  # 0 .. 0.95
    # PLDA scores are log-likelihood ratios, not cosines.
    plda_thresholds: tuple[float, ...] = tuple(float(t) for t in range(-40, 21, 3))
    # Centroids compared with enrolments (both averages of many steps) score
    # higher log-likelihood ratios than single steps, hence a wider grid.
    plda_enrolled_thresholds: tuple[float, ...] = tuple(
        float(t) for t in range(-40, 101, 5)
    )
    # Online and delayed modes also search these, with merging on and off.
    confirm_steps: tuple[int, ...] = (2, 4, 6)


@dataclass(frozen=True)
class EnrolmentScores:
    """Frame counts of how the named (enrolled) labels fit the truth; sum
    them to aggregate."""

    enrolled_speech: int  # speech of enrolled speakers
    enrolled_correct: int  # ... labelled with the speaker's own enrolment
    unknown_speech: int  # speech of everyone else
    unknown_as_enrolled: int  # ... labelled as some enrolled speaker

    @property
    def identification_accuracy(self) -> float:
        return self.enrolled_correct / max(self.enrolled_speech, 1)

    @property
    def false_acceptance(self) -> float:
        return self.unknown_as_enrolled / max(self.unknown_speech, 1)


@dataclass(frozen=True)
class EnrolmentConfig:
    # Held-out utterances (not in any conversation) per enrolled speaker,
    # about 3 s each.
    utterances_per_speaker: int = 10
    # How many of a group's speakers are enrolled; nested (the first n of one
    # seeded order), so conversations mix enrolled and unknown voices.
    n_enrolled: tuple[int, ...] = (0, 4, 8, 12)
    # The naming threshold is tuned for the lowest dev DER among those that
    # name at most this share of unknown speakers' speech after an enrolled
    # speaker (the DER alone barely penalises a wrong name).
    max_false_acceptance: float = 0.05
    seed: int = 0


# --- experiment: composition and results --------------------------------------


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig = DataConfig()
    features: FeatureConfig = FeatureConfig()
    vad: VadConfig = VadConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    clustering: ClusteringConfig = ClusteringConfig()
    conversations: ConversationConfig = ConversationConfig()
    tuning: TuningConfig = TuningConfig()
    enrolment: EnrolmentConfig = EnrolmentConfig()
    output_dir: Path = Path("data/runs/default")
    cache_dir: Path | None = Path("data/cache")


@dataclass(frozen=True)
class DiarizationResult:
    groups: SpeakerGroups
    # One row per method, window length and mode, with the tuned threshold.
    dev: pd.DataFrame
    eval: pd.DataFrame
    # The setting with the lowest online dev DER, ready for the live demo.
    model: DiarizerModel
