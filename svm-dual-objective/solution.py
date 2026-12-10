import numpy as np


def dual_objective(alpha: np.ndarray, y: np.ndarray, K: np.ndarray) -> float:
    """
    W(alpha) = sum(alpha) - 0.5 * sum_ij alpha_i alpha_j y_i y_j K_ij.
    Raise ValueError if alpha and y do not have length n, or K is not n by n.
    """
    alpha = np.asarray(alpha)
    y = np.asarray(y)
    K = np.asarray(K)
    if alpha.ndim != 1 or y.ndim != 1 or K.ndim != 2:
        raise ValueError()
    n = len(alpha)
    if len(y) != n or K.shape[0] != n or K.shape[1] != n:
        raise ValueError()
    v = alpha*y
    return float(np.sum(alpha) - 0.5* (v.T @ K @ v))

def is_dual_feasible(alpha: np.ndarray, y: np.ndarray, C: float, tol: float = 1e-9) -> bool:
    """
    True when 0 <= alpha_i <= C (within tol) for every i and sum(alpha_i * y_i)
    is zero (within tol). Raise ValueError for C < 0 or mismatched shapes.
    """
    alpha = np.asarray(alpha)
    y = np.asarray(y)
    if C < 0 or tol < 0 or alpha.ndim != 1 or y.ndim != 1 or len(alpha) != len(y):
        raise ValueError()
    for a in alpha:
        if a < -tol or a > C + tol:
            return False
    if np.abs(np.sum(alpha*y)) > tol:
        return False
    return True
