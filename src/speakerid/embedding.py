"""Speaker embeddings of short windows of voiced frames, pretrained on the
background speakers so that they also separate voices never seen before."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from speakerid.protocol import EmbeddingConfig, FrameFeatures, VadConfig, VoicedFrames
from speakerid.vad import stack_features, voiced

# A window with fewer voiced frames than this (0.2 s) gives no embedding.
MIN_WINDOW_FRAMES = 20
# Frames the UBM is fitted on, drawn at random from all background frames.
UBM_MAX_FRAMES = 200_000
# Rank of the PLDA speaker subspace (speechbrain's default), at most the
# LDA dimension.
PLDA_RANK = 100


def voiced_frames(frames: FrameFeatures, speaker: str, vad: VadConfig) -> VoicedFrames:
    mask = voiced(frames, vad)
    return VoicedFrames(
        speaker=speaker,
        features=stack_features(frames, mask),
        index=np.flatnonzero(mask),
    )


def _fit_scaler(background: Sequence[VoicedFrames]) -> StandardScaler:
    return StandardScaler().fit(np.concatenate([b.features for b in background]))


def _file_rows(file: VoicedFrames, scaler: StandardScaler) -> NDArray[np.float64]:
    """A background file's rows z-scored, as the stream sees them."""
    if len(file.features) == 0:  # a file without voiced frames
        return file.features
    return scaler.transform(file.features)


def fit_ubm(
    background: Sequence[VoicedFrames], config: EmbeddingConfig
) -> GaussianMixture:
    """Universal background model: one GMM of all background speakers' frames."""
    scaler = _fit_scaler(background)
    rows = np.concatenate([_file_rows(b, scaler) for b in background])
    rng = np.random.default_rng(config.seed)
    if len(rows) > UBM_MAX_FRAMES:
        rows = rows[rng.choice(len(rows), size=UBM_MAX_FRAMES, replace=False)]
    return GaussianMixture(
        n_components=config.ubm_components,
        covariance_type="diag",
        random_state=config.seed,
    ).fit(rows)


def window_stats(window: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.concatenate([window.mean(axis=0), window.std(axis=0)])


def ubm_supervector(
    window: NDArray[np.float64], ubm: GaussianMixture, relevance: float
) -> NDArray[np.float64]:
    """MAP-adapted UBM means (Reynolds et al. 2000), as offsets from the UBM
    scaled by sqrt(weight) / std, so that Euclidean distances approximate the
    KL divergence between the adapted models."""
    posteriors = ubm.predict_proba(window)  # (n_frames, n_components)
    counts = posteriors.sum(axis=0)
    first_order = posteriors.T @ window  # (n_components, n_features)
    alpha = (counts / (counts + relevance))[:, np.newaxis]
    means = first_order / np.maximum(counts, 1e-10)[:, np.newaxis]
    ubm_means = np.asarray(ubm.means_, dtype=np.float64)
    weights = np.asarray(ubm.weights_, dtype=np.float64)
    variances = np.asarray(ubm.covariances_, dtype=np.float64)  # diagonal
    adapted = alpha * means + (1 - alpha) * ubm_means
    scale = np.sqrt(weights)[:, np.newaxis] / np.sqrt(variances)
    return (scale * (adapted - ubm_means)).ravel()


def _unit_rows(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


@dataclass(frozen=True)
class PldaScorer:
    """Two-covariance PLDA scoring with matrices precomputed once, so scoring a
    step costs two matrix products instead of a speechbrain call."""

    mean: NDArray[np.float64]
    phi: NDArray[np.float64]
    psi: NDArray[np.float64]
    constant: float

    def llr(
        self, a: NDArray[np.float64], b: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        a, b = a - self.mean, b - self.mean
        a_part = 0.5 * np.einsum("ij,jk,ik->i", a, self.phi, a)
        b_part = 0.5 * np.einsum("ij,jk,ik->i", b, self.phi, b)
        return a_part[:, np.newaxis] + b_part + self.constant + a @ self.psi @ b.T


def fit_plda(vectors: NDArray[np.float64], speakers: Sequence[str]) -> PldaScorer:
    """PLDA (Prince & Elder 2007) fitted by speechbrain's EM on unit-length
    background embeddings (Garcia-Romero & Espy-Wilson 2011)."""
    # Imported here: speechbrain imports torch, which neither the live demo nor
    # loading a saved model needs.
    from speechbrain.processing.PLDA_LDA import PLDA, StatObject_SB

    n, dim = vectors.shape
    stats = StatObject_SB(
        modelset=np.array(speakers, dtype=object),
        segset=np.array([f"w{i}" for i in range(n)], dtype=object),
        start=np.array([None] * n),
        stop=np.array([None] * n),
        stat0=np.ones((n, 1)),
        stat1=vectors.astype(np.float64),
    )
    plda = PLDA(rank_f=min(PLDA_RANK, dim))
    plda.plda(stats)
    f, sigma = np.asarray(plda.F), np.asarray(plda.Sigma)
    # The same closed form as speechbrain's fast_PLDA_scoring.
    k = f.T @ np.linalg.inv(sigma) @ f
    identity = np.eye(k.shape[0])
    constant = (
        np.linalg.slogdet(np.linalg.inv(2 * k + identity))[1] / 2
        - np.linalg.slogdet(np.linalg.inv(k + identity))[1]
    )
    across = f @ f.T
    total_inv = np.linalg.inv(across + sigma)
    tmp = np.linalg.inv(across + sigma - across @ total_inv @ across)
    return PldaScorer(
        mean=np.asarray(plda.mean, dtype=np.float64),
        phi=total_inv - tmp,
        psi=total_inv @ across @ tmp,
        constant=float(constant),
    )


class EmbeddingModel:
    """Implements ``protocol.Embedder`` for the four methods."""

    def __init__(
        self, config: EmbeddingConfig, ubm: GaussianMixture | None = None
    ) -> None:
        self.config = config
        self.ubm = ubm
        self.scaler = StandardScaler()
        # (dimension, n_speakers - 1): the LDA projection; the fitted
        # scikit-learn object is not kept, as its within-speaker covariance
        # alone would make the saved model hundreds of MB.
        self.projection: NDArray[np.float64] | None = None
        self.plda: PldaScorer | None = None
        self.centre = np.zeros(0)

    def fit(
        self, background: Sequence[VoicedFrames], *, hop_s: float
    ) -> EmbeddingModel:
        self.scaler = _fit_scaler(background)
        # The raw window vectors (UBM supervectors above all) on all cores,
        # in runs of consecutive files, so their order stays that of the files.
        window_frames = round(self.config.window_s / hop_s)
        size = max(1, math.ceil(len(background) / (4 * joblib.cpu_count())))
        runs = joblib.Parallel(n_jobs=-1)(
            joblib.delayed(self._raw_windows)(
                background[i : i + size], window_frames=window_frames
            )
            for i in range(0, len(background), size)
        )
        windows = [w for run_windows, _ in runs for w in run_windows]
        speakers = [s for _, run_speakers in runs for s in run_speakers]
        # Cosine scoring needs vectors centred on the background mean. LDA's
        # eigen solver does not centre in transform(), so centre beforehand.
        self.centre = np.mean(windows, axis=0)
        if self.config.method != "stats":
            # Shrinkage keeps the within-speaker covariance of the 2688-dimensional
            # supervectors well conditioned. "stats" uses no speaker labels.
            lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(
                np.array(windows) - self.centre, speakers
            )
            # What the eigen solver's transform() multiplies by.
            self.projection = lda.scalings_[:, : len(lda.explained_variance_ratio_)]
        if self.config.method == "plda" and self.projection is not None:
            projected = (np.array(windows) - self.centre) @ self.projection
            self.plda = fit_plda(_unit_rows(projected), speakers)
        return self

    def normalise(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.scaler.transform(features)

    def embed(self, window: NDArray[np.float64]) -> NDArray[np.float64]:
        vector = self._raw(window) - self.centre
        if self.projection is not None:
            vector = vector @ self.projection
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def similarity(
        self, a: NDArray[np.float64], b: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # Inputs may be means of embeddings (speaker centroids), so they are
        # brought back to unit length, as the PLDA was trained on.
        a, b = _unit_rows(a), _unit_rows(b)
        if self.plda is not None:
            return self.plda.llr(a, b)
        return a @ b.T

    def _raw_windows(
        self, files: Sequence[VoicedFrames], *, window_frames: int
    ) -> tuple[list[NDArray[np.float64]], list[str]]:
        """The raw vector and speaker of every window of these files."""
        windows, speakers = [], []
        for file in files:
            for window in file_windows(
                file, _file_rows(file, self.scaler), window_frames=window_frames
            ):
                windows.append(self._raw(window))
                speakers.append(file.speaker)
        return windows, speakers

    def _raw(self, window: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.config.method in ("ubm", "plda"):
            if self.ubm is None:
                msg = f'method "{self.config.method}" needs a fitted UBM (fit_ubm)'
                raise ValueError(msg)
            return ubm_supervector(window, self.ubm, self.config.relevance)
        return window_stats(window)


def file_windows(
    file: VoicedFrames, rows: NDArray[np.float64], *, window_frames: int
) -> list[NDArray[np.float64]]:
    """Windows of ``window_frames`` frames of time, half overlapping, holding the
    file's voiced frames (as normalised ``rows``); a file shorter than a window
    gives one window."""
    if len(file.index) == 0:
        return []
    last = int(file.index[-1])
    starts = range(0, max(1, last - window_frames + 2), max(1, window_frames // 2))
    windows = []
    for start in starts:
        inside = (file.index >= start) & (file.index < start + window_frames)
        if inside.sum() >= MIN_WINDOW_FRAMES:
            windows.append(rows[inside])
    return windows


def fit_embedder(
    background: Sequence[VoicedFrames],
    config: EmbeddingConfig,
    *,
    hop_s: float,
    ubm: GaussianMixture | None = None,
) -> EmbeddingModel:
    return EmbeddingModel(config, ubm=ubm).fit(background, hop_s=hop_s)
