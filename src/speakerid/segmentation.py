"""Who speaks when: turn frame scores into a speaker label sequence.

Three decoders on the same classifier output:

- ``frame``: every frame on its own (argmax).
- ``window``: a sliding-window version of the file decision, i.e. a majority
  vote (KNN) or a summed log-likelihood (GMM) over the neighbouring frames.
- ``hmm``: an ergodic HMM with one state per speaker, the classifier as the
  emission model and a learned probability of staying with the same speaker,
  decoded with Viterbi.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import librosa
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d
from scipy.special import softmax

from speakerid.conversations import Conversation, FrameTruth
from speakerid.evaluation import ConversationPrediction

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


def decode_frames(frame_scores: NDArray[np.float64]) -> NDArray[np.intp]:
    return np.argmax(frame_scores, axis=1)


def decode_window(
    frame_scores: NDArray[np.float64], window_frames: int
) -> NDArray[np.intp]:
    # The window runs over voiced frames only, so it spans a little more time
    # than window_frames * hop wherever unvoiced frames were dropped.
    smoothed = uniform_filter1d(
        frame_scores, size=window_frames, axis=0, mode="nearest"
    )
    return np.argmax(smoothed, axis=1)


def decode_hmm(
    log_posteriors: NDArray[np.float64], *, acoustic_scale: float, self_loop: float
) -> NDArray[np.intp]:
    # Overlapping frames are far from independent, so raw posteriors are
    # overconfident and would outvote the transition penalty; the acoustic
    # scale (< 1) flattens them before decoding.
    posteriors = softmax(acoustic_scale * log_posteriors, axis=1).T
    transition = librosa.sequence.transition_loop(posteriors.shape[0], self_loop)
    path = librosa.sequence.viterbi_discriminative(posteriors, transition)
    return np.asarray(path, dtype=np.intp)


def fit_self_loop(truths: Sequence[FrameTruth]) -> float:
    """Self-loop probability whose expected stay, 1 / (1 - p), matches the mean
    number of voiced frames per turn."""
    lengths = np.concatenate(
        [np.unique(t.turn[t.turn >= 0], return_counts=True)[1] for t in truths]
    )
    return 1.0 - 1.0 / max(float(lengths.mean()), 1.0)


def decode(
    scored: ScoredConversation, decoder: Decoder, params: DecoderParams
) -> ConversationPrediction:
    match decoder:
        case "frame":
            path = decode_frames(scored.frame_scores)
        case "window":
            path = decode_window(scored.frame_scores, params.window_frames)
        case "hmm":
            path = decode_hmm(
                scored.log_posteriors,
                acoustic_scale=params.acoustic_scale,
                self_loop=params.self_loop,
            )
    return ConversationPrediction(
        conversation_id=scored.conversation.conversation_id,
        true=scored.truth.speaker,
        predicted=scored.classes[path],
        turn=scored.truth.turn,
    )


def _frame_accuracy(
    scored: Sequence[ScoredConversation], decoder: Decoder, params: DecoderParams
) -> float:
    predictions = [decode(s, decoder, params) for s in scored]
    true = np.concatenate([p.true for p in predictions])
    predicted = np.concatenate([p.predicted for p in predictions])
    in_turn = true != ""
    return float(np.mean(true[in_turn] == predicted[in_turn]))


def tune_decoders(
    scored: Sequence[ScoredConversation], config: SegmentationConfig, *, hop_s: float
) -> DecoderParams:
    """Grid search on conversations scored by CV-fold classifiers. The window
    length is tuned for the window decoder, the acoustic scale for the HMM;
    ties keep the earlier candidate."""
    base = DecoderParams(
        window_frames=1,
        acoustic_scale=1.0,
        self_loop=fit_self_loop([s.truth for s in scored]),
    )
    window_frames = max(
        (max(1, round(w / hop_s)) for w in config.window_s),
        key=lambda n: _frame_accuracy(
            scored, "window", DecoderParams(n, base.acoustic_scale, base.self_loop)
        ),
    )
    acoustic_scale = max(
        config.acoustic_scale,
        key=lambda a: _frame_accuracy(
            scored, "hmm", DecoderParams(window_frames, a, base.self_loop)
        ),
    )
    return DecoderParams(window_frames, acoustic_scale, base.self_loop)
