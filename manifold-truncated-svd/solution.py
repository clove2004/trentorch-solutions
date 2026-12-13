import numpy as np


def truncated_svd(X: np.ndarray, k: int):
    """
    Keep the top k singular triplets of X without centering. Returns
    (U_k, s_k, Vt_k). Raises ValueError when k is outside 1..min(n, d).
    """
    n, d = X.shape
    if not (1 <= k <= min(n, d)):
        raise ValueError()
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return U[:, :k], S[:k], Vt[:k]
