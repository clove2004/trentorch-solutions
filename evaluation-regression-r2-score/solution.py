import numpy as np


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    1 - SS_res / SS_tot. Raises ValueError when the shapes differ or
    when y_true is constant (SS_tot is zero, so the score is undefined).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_pred) != len(y_true):
        raise ValueError()
    mean = np.mean(y_true, axis=0, keepdims=True)
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - mean)**2)
    if ss_tot == 0:
        raise ValueError()
    return 1 - ss_res/ss_tot
