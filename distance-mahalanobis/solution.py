import numpy as np


def mahalanobis(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> float:
    """
    sqrt((x - y)^T cov^-1 (x - y)). Raise ValueError for shape mismatches,
    a cov that is not symmetric, or a cov that is not positive definite.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    cov = np.asarray(cov)

    d = len(x)
    if x.ndim != 1 or y.ndim != 1 or cov.ndim != 2:
        raise ValueError()
    if x.shape != y.shape or cov.shape != (len(x), len(x)):
        raise ValueError()
    if not np.allclose(cov, cov.T):
        raise ValueError()
    if np.any(np.linalg.eigvalsh(cov) <= 0):
        raise ValueError()

    z = np.linalg.solve(cov, x - y) # z = (cov^-1) @ (x - y)
    dist_sq = (x - y).T @ z
    dist_sq_mx = np.maximum(0, dist_sq)
    return float(np.sqrt(dist_sq_mx))
