import numpy as np


def cohens_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    (p_o - p_e) / (1 - p_e) for two labelings of the same items.
    Returns 1.0 when p_e is 1. Raises ValueError on length mismatch or empty input.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_pred) != len(y_true) or len(y_pred) == 0:
        raise ValueError()
    n = len(y_pred)
    po = np.sum(y_pred == y_true) / n
    unique_val = np.unique(y_true)
    pe = 0
    for val in unique_val:
        p_true = np.sum(y_true == val) / n
        p_pred = np.sum(y_pred == val) / n
        pe += p_pred * p_true
    if pe == 1.0:
        return 1.0
    return (po - pe)/(1 - pe)
