import numpy as np


def classical_mds(D: np.ndarray, k: int) -> np.ndarray:
    """
    Classical MDS coordinates of shape (n, k) from a distance matrix D.
    Raises ValueError when D is not a square symmetric matrix with zero
    diagonal, or when k is outside 1..n.
    """
    n = len(D)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or (not np.allclose(D, D.T)) or (not np.allclose(np.diag(D), 0)) or (not (1 <= k <= n)):
        raise ValueError()

    S = D ** 2
    ones = np.ones((n, 1))
    I = np.eye(n)
    J = I - (1/n)*(ones @ ones.T)
    B = -0.5 * J @ S @ J
    eigenvalues, eigenvectors = np.linalg.eigh(B)
    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:, ::-1]
    eigenvalues_k = eigenvalues[:k]
    eigenvectors_k = eigenvectors[:, :k]
    scores = eigenvectors_k @ np.diag(np.sqrt(np.maximum(eigenvalues_k, 0)))
    return scores
