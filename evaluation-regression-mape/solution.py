import numpy as np


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    100 * mean(|y_true - y_pred| / |y_true|). Raises ValueError when the
    shapes differ or when any y_true value is zero.
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if np.any(y_true == 0) or len(y_pred) != len(y_true):
        raise ValueError()
    return np.mean(np.abs(y_true - y_pred) / np.abs(y_true)) * 100
