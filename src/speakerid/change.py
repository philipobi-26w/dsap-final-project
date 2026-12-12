"""Speaker-change detection with the Bayesian information criterion (BIC,
Chen & Gopalakrishnan 1998): does one Gaussian explain the recent voiced frames
worse than two, one on either side of a split, by more than the two Gaussians'
extra parameters cost?

The streaming step embedder runs it on the voiced frames of the last few
seconds; after a change it embeds only the frames after the change point, so
the embedding no longer mixes in the previous speaker."""

import warnings

import numpy as np
import ruptures as rpt
from numpy.typing import NDArray
from ruptures.costs import CostNormal

# Cepstra c1..c12 of the z-scored frames: the classical BIC feature set. c0
# follows loudness, and full covariances of all 63 features cannot be
# estimated from a fraction of a second of frames.
BIC_COLUMNS = slice(1, 13)
# Candidate change points are tried every this many voiced frames.
JUMP = 5


class ChangeDetector:
    """``penalty`` weighs the BIC's parameter cost (the classical lambda, 1 in
    theory; higher means fewer detected changes). Each side of a change holds
    at least ``min_frames`` voiced frames."""

    def __init__(self, *, penalty: float, min_frames: int) -> None:
        self.penalty = penalty
        self.min_frames = min_frames
        with warnings.catch_warnings():
            # ruptures announces its small diagonal bias on every instance.
            warnings.simplefilter("ignore", UserWarning)
            self._cost = CostNormal()
        self._search = rpt.Binseg(
            custom_cost=self._cost, min_size=min_frames, jump=JUMP
        )

    def change_point(self, rows: NDArray[np.float64]) -> int | None:
        """Row index where the speaker most likely changes, if the BIC says
        the change is real; rows are z-scored frame features in time order."""
        signal = rows[:, BIC_COLUMNS]
        n, d = signal.shape
        if n < 2 * self.min_frames + JUMP:
            return None
        split = self._search.fit(signal).predict(n_bkps=1)[0]
        # CostNormal's error is n log det(covariance), twice the negative
        # log-likelihood up to a constant.
        gain = 0.5 * (
            self._cost.error(0, n)
            - self._cost.error(0, split)
            - self._cost.error(split, n)
        )
        parameters = d + d * (d + 1) / 2  # one more mean and covariance
        return split if gain > self.penalty * 0.5 * parameters * np.log(n) else None
