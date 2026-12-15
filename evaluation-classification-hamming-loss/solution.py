import numpy as np


def hamming_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Fraction of entries that differ. Accepts 1-D labels or 2-D binary
    matrices of shape (n_samples, n_labels). Raises ValueError on shape
    mismatch or empty input.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError()
    if y_true.ndim not in (1, 2):
        raise ValueError()
    if y_true.size == 0:
        raise ValueError()
    return float(np.mean(y_true != y_pred))
