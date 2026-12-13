import numpy as np


def kernel_pca(X: np.ndarray, n_components: int, gamma=None) -> np.ndarray:
    """
    Kernel PCA scores of shape (n, n_components). gamma=None uses the linear
    kernel, otherwise an RBF kernel with that gamma. Raises ValueError for an
    out-of-range n_components or a nonpositive gamma.
    """
    n, d = X.shape
    if not (1 <= n_components <= n):
        raise ValueError()
    if gamma is not None and gamma <= 0:
        raise ValueError()
    if gamma is None:
        K = X @ X.T
    else:
        dist_sq = np.sum((X[:, None, :] - X[None, :, :])**2, axis=2)
        K = np.exp(-gamma*dist_sq)
    one_n = np.full((n, n), 1/n)
    K_center = K - one_n @ K - K @ one_n + one_n @ K @ one_n
    eigenvalues, eigenvectors = np.linalg.eigh(K_center)

    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:, ::-1]

    eigenvalues_comp = eigenvalues[:n_components]
    eigenvectors_comp = eigenvectors[:, :n_components]
    scores = eigenvectors_comp @ np.diag(np.sqrt(eigenvalues_comp))
    return scores
