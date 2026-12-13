import numpy as np


def zca_whiten(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    ZCA whitening of X (centered, then decorrelated and rescaled to unit
    variance while staying as close to the original axes as possible).
    Raises ValueError for fewer than 2 rows or negative eps.
    """
    n = len(X)
    if n < 2 or eps < 0:
        raise ValueError()
    mean = np.mean(X, axis=0, keepdims=True)
    X_centerd = X - mean
    C = (X_centerd.T @ X_centerd) / (n - 1) # (d, d)
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    val_len = len(eigenvalues)
    vec_new = np.zeros((val_len, val_len))
    np.fill_diagonal(vec_new, 1 / np.sqrt(eigenvalues + eps))
    W = eigenvectors @ vec_new @ eigenvectors.T
    return X_centerd @ W
