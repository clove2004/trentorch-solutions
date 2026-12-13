import numpy as np


def minkowski(x: np.ndarray, y: np.ndarray, p: float) -> float:
    """
    Minkowski distance with exponent p >= 1 (p may be float('inf')).
    Raise ValueError for mismatched shapes, non-1-D inputs, or p < 1.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError()
    if p < 1:
        raise ValueError()
    diff = np.abs(x - y)
    if p == float('inf'):
        return float(np.max(diff))
    return float(np.sum(diff ** p) ** (1.0/p))
