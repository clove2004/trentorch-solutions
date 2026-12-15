import numpy as np


def s3vm_objective(
    w: np.ndarray,
    b: float,
    X_l: np.ndarray,
    y_l: np.ndarray,
    X_u: np.ndarray,
    C: float,
    C_u: float,
) -> float:
    """
    0.5 ||w||^2 + C * sum_l max(0, 1 - y f) + C_u * sum_u max(0, 1 - |f|),
    with f = X w + b. Raise ValueError for labels outside {-1, +1}, negative
    C or C_u, or shape mismatches.
    """
    w = np.asarray(w)
    X_l = np.asarray(X_l)
    y_l = np.asarray(y_l)
    X_u = np.asarray(X_u)
    if C < 0 or C_u < 0:
        raise ValueError()
    if not np.all(np.isin(y_l, [-1, 1])):
        raise ValueError()
    return 0.5 * np.sum(w*w) + C * np.sum(np.maximum(0, 1 - y_l * (X_l @ w + b))) + C_u * np.sum(np.maximum(0, 1 - np.abs(X_u @ w + b)))
