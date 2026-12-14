import numpy as np


def explained_variance_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    1 - Var(y_true - y_pred) / Var(y_true), with population variance
    (ddof = 0). Raises ValueError when the shapes differ or when y_true
    is constant.
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if len(y_pred) != len(y_true):
        raise ValueError()
    var_y = np.var(y_true)
    var_r = np.var(y_true - y_pred)
    if var_y == 0:
        raise ValueError()
    return 1.0 - var_r/var_y
