"""Speaker embeddings of short windows of voiced frames, pretrained on the
background speakers so that they also separate voices never seen before."""

from collections.abc import Sequence
from dataclasses import dataclass

import bottleneck as bn
import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri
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


class FeatureWarper:
    """Causal feature warping (Pelecanos & Sridharan 2001): every feature of a
    row is replaced by the standard normal quantile of its rank among the last
    ``window`` rows (fewer at the start)."""

    def __init__(self, window: int) -> None:
        self.window = max(1, window)
        self._history: NDArray[np.float64] | None = None

    def warp(self, rows: NDArray[np.float64]) -> NDArray[np.float64]:
        if len(rows) == 0:
            return rows
        history = rows[:0] if self._history is None else self._history
        combined = np.concatenate([history, rows])
        # Rank of each row's value within its window, scaled to [-1, 1].
        # bottleneck needs window <= length; a shorter input fits in one window.
        window = min(self.window, len(combined))
        scaled = bn.move_rank(combined, window, min_count=1, axis=0)
        scaled = scaled[len(history) :]
        seen = np.arange(len(history) + 1, len(combined) + 1)
        n = np.minimum(seen, self.window)[:, np.newaxis]
        self._history = combined[max(0, len(combined) - (self.window - 1)) :]
        rank = (scaled + 1) * (n - 1) / 2  # 0 .. n - 1, ties averaged
        return ndtri((rank + 0.5) / n)


def warper(config: EmbeddingConfig, hop_s: float) -> FeatureWarper | None:
    if config.warp_s is None:
        return None
    if config.cmn_prior_s is not None:
        msg = "choose one channel normalisation: warp_s or cmn_prior_s"
        raise ValueError(msg)
    return FeatureWarper(round(config.warp_s / hop_s))


def _fit_scaler(background: Sequence[VoicedFrames]) -> StandardScaler:
    return StandardScaler().fit(np.concatenate([b.features for b in background]))


def _file_rows(
    file: VoicedFrames, scaler: StandardScaler, config: EmbeddingConfig, hop_s: float
) -> NDArray[np.float64]:
    """A background file's rows as the stream sees them: z-scored and, with
    warping, warped with a fresh warper (each file is its own session)."""
    if len(file.features) == 0:  # a file without voiced frames
        return file.features
    rows = scaler.transform(file.features)
    file_warper = warper(config, hop_s)
    return rows if file_warper is None else file_warper.warp(rows)


def fit_ubm(
    background: Sequence[VoicedFrames], config: EmbeddingConfig, *, hop_s: float
) -> GaussianMixture:
    """Universal background model: one GMM of all background speakers' frames."""
    scaler = _fit_scaler(background)
    rows = np.concatenate([_file_rows(b, scaler, config, hop_s) for b in background])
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
        self.lda: LinearDiscriminantAnalysis | None = None
        self.plda: PldaScorer | None = None
        self.centre = np.zeros(0)

    def fit(
        self, background: Sequence[VoicedFrames], *, hop_s: float
    ) -> EmbeddingModel:
        self.scaler = _fit_scaler(background)
        windows, speakers = [], []
        for file in background:
            for window in _file_windows(
                file,
                _file_rows(file, self.scaler, self.config, hop_s),
                window_frames=round(self.config.window_s / hop_s),
            ):
                windows.append(self._raw(window))
                speakers.append(file.speaker)
        # Cosine scoring needs vectors centred on the background mean. LDA's
        # eigen solver does not centre in transform(), so centre beforehand.
        self.centre = np.mean(windows, axis=0)
        if self.config.method != "stats":
            # Shrinkage keeps the within-speaker covariance of the 4032-dimensional
            # supervectors well conditioned. "stats" uses no speaker labels.
            self.lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(
                np.array(windows) - self.centre, speakers
            )
        if self.config.method == "plda" and self.lda is not None:
            projected = self.lda.transform(np.array(windows) - self.centre)
            self.plda = fit_plda(_unit_rows(projected), speakers)
        return self

    def normalise(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.scaler.transform(features)

    def embed(self, window: NDArray[np.float64]) -> NDArray[np.float64]:
        vector = self._raw(window) - self.centre
        if self.lda is not None:
            vector = self.lda.transform(vector[np.newaxis])[0]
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

    def _raw(self, window: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.config.method in ("ubm", "plda"):
            if self.ubm is None:
                msg = f'method "{self.config.method}" needs a fitted UBM (fit_ubm)'
                raise ValueError(msg)
            return ubm_supervector(window, self.ubm, self.config.relevance)
        return window_stats(window)


def _file_windows(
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
