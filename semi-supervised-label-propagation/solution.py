import numpy as np


def propagate(W: np.ndarray, Y0: np.ndarray, alpha: float, iters: int) -> np.ndarray:
    """
    Label propagation F <- alpha * S F + (1 - alpha) * Y0 with
    S = D^(-1/2) W D^(-1/2), starting from F = Y0, for `iters` iterations.
    Raise ValueError for a non-symmetric or negative W, a zero-degree node,
    alpha outside (0, 1), a negative iteration count, or a shape mismatch.
    """
    W = np.asarray(W)
    Y0 = np.asarray(Y0)

    if W.ndim != 2 or W.shape[0] != W.shape[1] or not np.allclose(W, W.T) or np.any(W < 0):
        raise ValueError()
    if not np.isfinite(alpha) or not (0 < alpha < 1):
        raise ValueError()
    if iters < 0:
        raise ValueError()
    deg = np.sum(W, axis=1)
    if np.any(deg <= 0):
        raise ValueError()
    D_inv_sqrt = np.diag(1/np.sqrt(deg))
    S = D_inv_sqrt @ W @ D_inv_sqrt
    F = Y0.copy()
    for _ in range (iters):
        F = alpha * S @ F + (1 - alpha) * Y0
    return F
