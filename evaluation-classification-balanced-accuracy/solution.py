import numpy as np


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean of per-class recall over the classes present in y_true.
    Raises ValueError on length mismatch or empty input.
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if len(y_pred) != len(y_true) or len(y_true) == 0:
        raise ValueError()
    unique_val = np.unique(y_true)
    ans = 0
    for c in unique_val:
        n_c = np.sum(y_true == c)
        TP_c = np.sum((y_true == c) & (y_pred == c))
        ans += TP_c/n_c
    return ans / len(unique_val)
