import numpy as np
from numpy.typing import ArrayLike


def expected_calibration_error(confidences: ArrayLike, correct: ArrayLike, n_bins: int = 10) -> float:
    """Weighted mean gap between accuracy and confidence over equal-width bins."""
    confs = np.asarray(confidences, dtype=float)
    corrs = np.asarray(correct, dtype=float)
    n = len(confs)
    if n == 0:
        return 0.0
    bins = np.arange(1, n_bins + 1, dtype=float)/n_bins
    ECE = 0
    for i in range (n_bins):
        if i == 0:
            mask = (confs >= 0) & (confs <= bins[i])
        else:
            mask = (confs > bins[i - 1]) & (confs <= bins[i])
        s = np.sum(mask)
        if s == 0:
            continue 
        ECE += s * np.abs(np.mean(confs[mask]) - np.mean(corrs[mask]))
    return ECE/n


def brier_score(probs: ArrayLike, outcomes: ArrayLike) -> float:
    """Mean squared error between predicted probabilities and 0/1 outcomes."""
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    return np.mean((probs - outcomes)**2)
