"""Speaker embeddings of short windows of voiced frames, pretrained on the
background speakers so that they also separate voices never seen before."""

from collections.abc import Sequence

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


def voiced_frames(frames: FrameFeatures, speaker: str, vad: VadConfig) -> VoicedFrames:
    mask = voiced(frames, vad)
    return VoicedFrames(
        speaker=speaker,
        features=stack_features(frames, mask),
        index=np.flatnonzero(mask),
    )


def _fit_scaler(background: Sequence[VoicedFrames]) -> StandardScaler:
    return StandardScaler().fit(np.concatenate([b.features for b in background]))


def fit_ubm(
    background: Sequence[VoicedFrames], config: EmbeddingConfig
) -> GaussianMixture:
    """Universal background model: one GMM of all background speakers' frames."""
    scaler = _fit_scaler(background)
    rows = scaler.transform(np.concatenate([b.features for b in background]))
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


class EmbeddingModel:
    """Implements ``protocol.Embedder`` for the three methods."""

    def __init__(
        self, config: EmbeddingConfig, ubm: GaussianMixture | None = None
    ) -> None:
        self.config = config
        self.ubm = ubm
        self.scaler = StandardScaler()
        self.lda: LinearDiscriminantAnalysis | None = None
        self.centre = np.zeros(0)

    def fit(
        self, background: Sequence[VoicedFrames], *, hop_s: float
    ) -> EmbeddingModel:
        self.scaler = _fit_scaler(background)
        windows, speakers = [], []
        for file in background:
            for window in _file_windows(
                file, self.scaler, window_frames=round(self.config.window_s / hop_s)
            ):
                windows.append(self._raw(window))
                speakers.append(file.speaker)
        # Cosine scoring needs vectors centred on the background mean. LDA's
        # eigen solver does not centre in transform(), so centre beforehand.
        self.centre = np.mean(windows, axis=0)
        if self.config.method != "stats":
            # Shrinkage keeps the within-speaker covariance of the 896-dimensional
            # supervectors well conditioned. "stats" uses no speaker labels.
            self.lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(
                np.array(windows) - self.centre, speakers
            )
        return self

    def normalise(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.scaler.transform(features)

    def embed(self, window: NDArray[np.float64]) -> NDArray[np.float64]:
        vector = self._raw(window) - self.centre
        if self.lda is not None:
            vector = self.lda.transform(vector[np.newaxis])[0]
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def _raw(self, window: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.config.method == "ubm":
            if self.ubm is None:
                msg = 'method "ubm" needs a fitted UBM (embedding.fit_ubm)'
                raise ValueError(msg)
            return ubm_supervector(window, self.ubm, self.config.relevance)
        return window_stats(window)


def _file_windows(
    file: VoicedFrames, scaler: StandardScaler, *, window_frames: int
) -> list[NDArray[np.float64]]:
    """Windows of ``window_frames`` frames of time, half overlapping, holding the
    file's voiced frames; a file shorter than a window gives one window."""
    if len(file.index) == 0:
        return []
    rows = scaler.transform(file.features)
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
