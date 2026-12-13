import numpy as np


def lle_weights(X: np.ndarray, k: int, reg: float = 1e-3) -> np.ndarray:
    """
    n by n reconstruction weights. Row i has k nonzero entries that sum to 1,
    on the k nearest neighbours of point i (self excluded).
    Raise ValueError if X is not 2-D or k is not in [1, n).
    """
    n, d = X.shape
    if not (1 <= k < n):
        raise ValueError()
    W = np.zeros((n, n))
    dists = np.sum((X[:, None, :] - X[None, :, :])**2, axis=2)

    # (n, k)
    id_KNN = np.argsort(dists, axis=1)[:, 1:k + 1]
    for i in range (n):
        Z = X[id_KNN[i]] - X[i:i + 1] # (k, d)
        G = Z @ Z.T # (k, k)
        trace_G = np.trace(G)
        reg_val = reg * trace_G if trace_G > 0 else reg
        G_reg = G + reg_val * np.eye(k)
        w = np.linalg.solve(G_reg, np.ones(k))
        w = w / np.sum(w)
        W[i, id_KNN[i]] = w
    return W        

def lle_embedding(W: np.ndarray, dim: int) -> np.ndarray:
    """
    n by dim embedding from the eigenvectors of (I - W)^T (I - W) with
    eigenvalues ranked 2nd through (dim + 1)th. Raise ValueError for a
    non-square W or dim not in [1, n).
    """
    n = len(W)
    if not (1 <= dim < n):
        raise ValueError()
    M = (np.eye(n) - W).T @ (np.eye(n) - W)
    eigenvalues, eigenvectors = np.linalg.eigh(M)

    return eigenvectors[:, 1:dim + 1]
