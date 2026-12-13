import numpy as np


def explained_variance_ratio(X: np.ndarray) -> np.ndarray:
    """
    Fraction of total variance explained by each principal component, sorted
    in descending order. Raises ValueError when X has fewer than 2 rows.
    """
    n = len(X)
    if n < 2:
        raise ValueError()
    X_centerd = X - np.mean(X, axis=0, keepdims=True)
    S = np.linalg.svd(X_centerd, compute_uv=False)
    var = (S**2) / (n - 1)
    total_var = np.sum(var)
    if total_var == 0:
        return np.zeros_like(var)
    return var / total_var
