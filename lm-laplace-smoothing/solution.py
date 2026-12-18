import numpy as np


def smoothed_probabilities(counts: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """
    Add-alpha smoothing. Returns an array of the same shape whose rows
    each sum to 1: (counts + alpha) / (row total + alpha * V).
    """
    # TODO: Add alpha, then normalise each row.
    V = len(counts)
    counts_smooth = counts + alpha
    return counts_smooth / np.sum(counts_smooth, axis=1, keepdims=True)
