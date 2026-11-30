"""Frame classifiers with a file-level decision: KNN vote and per-speaker GMMs."""

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray
from scipy.special import log_softmax
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier

# With K = 5 most speakers get exactly zero probability on a frame. Flooring
# keeps their log-probability finite, so the HMM decoder can still bridge a
# single misclassified frame instead of being forced to follow it.
KNN_PROBABILITY_FLOOR = 1e-3


@dataclass(frozen=True)
class KnnConfig:
    n_neighbors: int = 5


@dataclass(frozen=True)
class GmmConfig:
    n_components: int = 32
    covariance_type: Literal["full", "tied", "diag", "spherical"] = "diag"
    seed: int = 0


def inverse_square(distances: NDArray[np.float64]) -> NDArray[np.float64]:
    # MATLAB's DistanceWeight="squaredinverse"; sklearn only offers 1/d built in.
    return 1.0 / (distances**2 + np.finfo(np.float64).eps)


def decide_file(frame_scores: NDArray[np.float64], classes: NDArray[np.str_]) -> str:
    """Speaker with the highest score summed over a file's frames."""
    # argmax takes the first maximum, so ties go to the earliest sorted speaker.
    return str(classes[int(np.argmax(frame_scores.sum(axis=0)))])


class KnnClassifier:
    def __init__(self, config: KnnConfig) -> None:
        self.model = KNeighborsClassifier(
            n_neighbors=config.n_neighbors, weights=inverse_square, n_jobs=-1
        )
        self.classes: NDArray[np.str_] = np.array([], dtype=str)

    def fit(self, features: NDArray[np.float64], speakers: NDArray[np.str_]) -> Self:
        self.classes = np.unique(speakers)
        self.model.fit(features, speakers)
        return self

    def frame_scores(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """(n_frames, n_speakers) one-hot votes; summed per file they give the
        majority vote."""
        predicted = self.model.predict(features)
        return (predicted[:, np.newaxis] == self.classes).astype(np.float64)

    def frame_log_posteriors(
        self, features: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """(n_frames, n_speakers) log of the distance-weighted neighbour share."""
        probabilities = self.model.predict_proba(features)
        return log_softmax(
            np.log(np.maximum(probabilities, KNN_PROBABILITY_FLOOR)), axis=1
        )

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.str_]:
        return self.classes[np.argmax(self.frame_scores(features), axis=1)]


class GmmClassifier:
    """One GMM per speaker; a file goes to the speaker with the highest total
    log-likelihood over its frames (Reynolds & Rose, 1995)."""

    def __init__(self, config: GmmConfig) -> None:
        self.config = config
        self.classes: NDArray[np.str_] = np.array([], dtype=str)
        self.models: list[GaussianMixture] = []

    def fit(self, features: NDArray[np.float64], speakers: NDArray[np.str_]) -> Self:
        self.classes = np.unique(speakers)
        self.models = [
            GaussianMixture(
                n_components=self.config.n_components,
                covariance_type=self.config.covariance_type,
                random_state=self.config.seed,
            ).fit(features[speakers == speaker])
            for speaker in self.classes
        ]
        return self

    def frame_scores(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """(n_frames, n_speakers) log p(x | speaker); summed per file they give
        the file log-likelihood. Speaker priors are uniform, since the
        stratified split keeps the speakers balanced."""
        return np.column_stack([model.score_samples(features) for model in self.models])

    def frame_log_posteriors(
        self, features: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """(n_frames, n_speakers) log p(speaker | x) under uniform priors."""
        return log_softmax(self.frame_scores(features), axis=1)

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.str_]:
        return self.classes[np.argmax(self.frame_scores(features), axis=1)]


type SpeakerClassifier = KnnClassifier | GmmClassifier
