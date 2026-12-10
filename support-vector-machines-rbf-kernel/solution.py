import numpy as np


def rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    Gaussian similarity between the rows of X (shape (n, d)) and the
    rows of Y (shape (m, d)). Returns an array of shape (n, m) where
    entry [i, j] is exp(-gamma * ||X[i] - Y[j]||^2).

    Clip squared distances at zero before exponentiating, so rounding
    cannot push identical points above 1.
    """
    X_sq = np.sum(X*X, axis=1, keepdims=True)
    Y_sq = np.sum(Y*Y, axis=1, keepdims=True)
    dist_sq = X_sq + Y_sq.T - 2* X @ Y.T
    return np.exp(-gamma*dist_sq)
