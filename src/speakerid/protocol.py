"""Configs and the data structures passed between the pipeline stages.

Every stage imports its inputs and outputs from here, so this file is the
whole interface of the pipeline. The data flow, as ``stage: input -> output``:

Training (``training.train``: one model per method and window)
    data.split_speakers         DataConfig -> SpeakerGroups
                                (background: VCTK)
    data.list_utterances        background speakers -> Utterances
    features.extract_files      Utterances, FeatureConfig -> FrameFeatures per file
    embedding.voiced_frames     FrameFeatures, speaker, VadConfig -> VoicedFrames
    embedding.fit_ubm           VoicedFrames, EmbeddingConfig -> UBM ("ubm", "plda")
    embedding.fit_embedder      VoicedFrames, EmbeddingConfig -> Embedder
                                (PLDA via speechbrain for "plda")
    training.tune_clustering    dev Steps, Recordings -> ClusteringConfig
                                (each mode's settings, lowest dev DER)
    training.tune_enrolment     DiarizerModel, dev Recordings -> naming thresholds
                                => DiarizerModel

Streaming (``streaming.Diarizer``; the live demo and the testing share it)
    features.StreamingFeatures  audio blocks -> FrameFeatures (causal chunks)
    vad.SileroVad               audio samples, FrameFeatures -> VadMasks
                                (the energy Vad is kept for the VAD experiment)
    streaming.StepEmbedder      FrameFeatures, Embedder -> Steps
                                (one embedding per step over a sliding window)
    diarization.OnlineClusterer Step embeddings, Similarity -> speaker indices
    diarization.enrolled_names  online centroids, enrolments -> names
                                (on top of the clustering, which it leaves alone)
    diarization.to_spans        Steps, labels -> Spans ("Speaker 1", ...)

Testing (``testing.evaluate``: a trained model on a group's conversations;
the dev conversations tune the model, the eval ones are reported)
    conversations.build_conversations
                                dev/eval Utterances, ConversationConfig
                                -> Conversations
    conversations.stream_conversations
                                Conversations, FeatureConfig -> FrameFeatures
    conversations.frame_truth   Conversation -> true speaker per frame
                                => Recordings (testing.load_recordings)
    streaming.embed_steps       FrameFeatures, DiarizerModel parts -> Steps
                                (testing.embed_recordings)
    diarization.cluster_online | cluster_delayed | cluster_spectral
                                Steps, ClusteringConfig, Similarity -> labels
    evaluation.score_diarization
                                labels, Steps, truth -> DiarizationScores
                                (testing.score_mode) => one row per mode

Worse audio (``augment``; the audio-quality experiment)
    augment.degrade_conversation
                                Conversation, Degradation, NoisePool -> audio
                                (a simulated room, noise, a laptop microphone)
    augment.stream_degraded     Conversations, Degradation -> FrameFeatures
    augment.extract_augmented   background Utterances, AugmentConfig
                                -> FrameFeatures of degraded copies

Enrolment (``enrolment``; ``training.tune_enrolment`` tunes the naming
thresholds, ``testing.evaluate_enrolment`` measures them)
    enrolment.held_out_utterances
                                Utterances, Conversations -> unused Utterances
    enrolment.enrol_steps       name, Steps -> EnrolledSpeaker
    enrolment.load_enrolled     run folder WAVs, DiarizerModel -> EnrolledSpeakers
    evaluation.score_enrolment  labels, truth, enrolled names -> EnrolmentScores

``ExperimentConfig`` composes all stage configs; ``scripts/compare.py`` trains
and tests a model for every method and window of ``TuningConfig``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

# --- data: corpus and speaker groups ------------------------------------------

type Mic = Literal["mic1", "mic2"]


@dataclass(frozen=True)
class DataConfig:
    root: Path = Path("data/VCTK-Corpus-0.92")
    mic: Mic = "mic2"
    # Dev and eval speakers are drawn gender-balanced from VCTK; every other
    # usable speaker is a background speaker, used only for pretraining.
    n_dev_speakers: int = 12
    n_eval_speakers: int = 12
    background_files_per_speaker: int = 100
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


# --- augment: worse audio on purpose ------------------------------------------


@dataclass(frozen=True)
class Degradation:
    """The acoustic path of one recording: room, background noise, microphone."""

    # Reverberation time of a simulated shoebox room; None: no room.
    rt60_s: float | None = None
    # Distance of each talker from the microphone.
    distance_m: tuple[float, float] = (1.0, 2.5)
    # Speech-to-noise ratio of the background noise; None: no noise.
    snr_db: float | None = None
    # Band-limited, coloured, compressed and hissing, like a laptop microphone.
    laptop: bool = False


@dataclass(frozen=True)
class NoisePool:
    """Where background noise comes from; the pretraining and test pools are
    disjoint."""

    clips: tuple[Path, ...]  # environmental sounds (ESC-50)
    babble: tuple[Utterance, ...] = ()  # utterances summed into babble


@dataclass(frozen=True)
class AugmentConfig:
    """Degraded copies of the background files for pretraining, each with a
    random room, noise and microphone drawn from these ranges."""

    esc50_root: Path = Path("data/ESC-50")
    copies: int = 1
    rt60_s: tuple[float, float] = (0.2, 0.9)
    distance_m: tuple[float, float] = (0.5, 3.0)
    snr_db: tuple[float, float] = (5.0, 20.0)
    seed: int = 0


# --- features: per-frame MFCC, pitch, ZCR, energy -----------------------------


@dataclass(frozen=True)
class FeatureConfig:
    # 16 kHz and a 10 ms hop instead of MathWorks' 48 kHz / 5 ms: speech energy
    # sits well below 8 kHz, and fewer frames keep streaming cheap.
    sample_rate: int = 16_000
    frame_length_s: float = 0.030
    hop_s: float = 0.010
    # 13 MFCCs from 40 mel bands, as MathWorks uses: 20 were no better, and
    # 30 or 40 clearly worse for the UBM embeddings (data/experiments/
    # feature-count); fewer dimensions keep the supervector small.
    n_mfcc: int = 13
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
    # Speech detection: the pretrained Silero VAD on the audio (default), or
    # an energy threshold over a running noise floor (kept for the VAD
    # comparison in experiments/vad.py). Voiced frames are pitched and not
    # noise-like under either; with Silero they must also be speech.
    method: Literal["silero", "energy"] = "silero"
    # Energy method only: a frame needs this much energy above the noise
    # floor. The floor is relative, so the VAD survives a different gain.
    margin_db: float = 12.0
    floor_quantile: float = 0.05
    history_s: float = 20.0
    # ZCR is crossings per sample, independent of scale (MathWorks' 0.2).
    # None: voiced frames need a pitch only.
    max_zcr: float | None = 0.2
    # Silero only: speech starts at this speech probability and ends below
    # speech_off (hysteresis; experiments/vad.py measured 0.5 / 0.35).
    speech_on: float = 0.5
    speech_off: float = 0.35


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

type Mode = Literal["online", "delayed", "spectral"]
MODES: tuple[Mode, ...] = ("online", "delayed", "spectral")


@dataclass(frozen=True)
class ClusteringConfig:
    # Similarity (cosine, or PLDA log-likelihood ratio) below which a window
    # opens a new speaker (online).
    online_threshold: float = 0.5
    # Spectral clustering keeps this upper fraction of each row's affinities
    # (p-percentile) and picks the number of speakers from the eigengap.
    spectral_threshold: float = 0.95
    # Consecutive dissimilar steps needed before a new speaker is created.
    confirm_steps: int = 2
    # Merge two online speakers once their centroids reach online_threshold.
    merge_speakers: bool = True
    # Cosine similarity between a speaker's centroid and an enrolment needed
    # to name the speaker after the enrolled one (training.tune_enrolment;
    # None: enrolled speakers are not named).
    enrolled_threshold: float | None = None
    # The delayed mode runs the online clusterer with its own tuned settings
    # and labels each step delay_s later, by the speaker whose centroid by
    # then is most similar to the window centred on the step. Beyond ~2 s a
    # longer delay did not lower the DER further.
    delay_s: float = 2.0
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
    """Everything the live demo needs; ``training.train`` fits it."""

    features: FeatureConfig
    vad: VadConfig
    embedder: Embedder
    clustering: ClusteringConfig
    # The speakers it was pretrained (background) and tuned (dev) on; testing
    # takes its eval speakers from here, so it never meets a voice it has seen.
    groups: SpeakerGroups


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
class Recordings:
    """Conversations of one speaker group, streamed to features, with the true
    speaker of every frame ("" in pauses) and the waveform behind every
    frames tuple (the Silero VAD runs on it; empty where only features were
    kept, which the energy VAD does not mind)."""

    conversations: tuple[Conversation, ...]
    frames: tuple[FrameFeatures, ...]
    truth: tuple[NDArray[np.str_], ...]
    audio: tuple[NDArray[np.float32], ...] = ()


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
    # The methods and window lengths that scripts/compare.py trains a model
    # for; training searches the rest on dev conversations for each of them.
    methods: tuple[EmbeddingMethod, ...] = EMBEDDING_METHODS
    window_s: tuple[float, ...] = (0.75, 1.5, 3.0)
    thresholds: tuple[float, ...] = tuple(i / 20 for i in range(20))  # 0 .. 0.95
    # PLDA scores are log-likelihood ratios, not cosines.
    plda_thresholds: tuple[float, ...] = tuple(float(t) for t in range(-40, 21, 3))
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
    # How many of a group's speakers are enrolled: the first n of n_orders
    # random orders each, so conversations mix enrolled and unknown voices and
    # the false acceptance is estimated from many combinations.
    n_enrolled: tuple[int, ...] = (4, 8, 12)
    n_orders: int = 5
    # The naming threshold names the most enrolled speech correctly on dev
    # among those giving at most this share of unknown speech an enrolled name.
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
