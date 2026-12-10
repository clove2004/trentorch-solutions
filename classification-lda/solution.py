import numpy as np


def lda_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Returns (w, b) for the linear discriminant boundary, computed from
    per-class means, one shared (pooled) covariance matrix, and class priors.
    """
    # TODO: Split X by class, compute each class's mean and the pooled
    # (shared) covariance, then derive w and b from Theory's formulas.
    X0, X1 = X[y == 0], X[y == 1]
    mean0 = np.mean(X0, axis=0)
    mean1 = np.mean(X1, axis=0)
    n0, n1 = len(X0), len(X1)
    S = (X0 - mean0).T @ (X0 - mean0) + (X1 - mean1).T @ (X1 - mean1)
    S /= (n0 + n1 - 2)
    S_inv = np.linalg.pinv(S)
    w = S_inv @ (mean1 - mean0)
    b = -0.5*mean1.T @ S_inv @ mean1 + 0.5 * mean0.T @ S_inv @ mean0 + np.log(n1/n0)
    return w, b.item()
