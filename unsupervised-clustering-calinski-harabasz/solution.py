import numpy as np


def calinski_harabasz_index(X: np.ndarray, labels: np.ndarray) -> float:
    """
    (B / (k - 1)) / (W / (n - k)): between-cluster over within-cluster
    dispersion. Raises ValueError unless 2 <= k < n. Returns inf when W is 0.
    """
    unique_vals, counts = np.unique(labels, return_counts=True)
    k = len(unique_vals)
    n = len(X)
    if k < 2 or k == n:
        raise ValueError()
    c = np.mean(X, axis=0)
    centroid = np.zeros((k, X.shape[1]))
    for i in range(k):
        centroid[i] = np.mean(X[labels == unique_vals[i]], axis=0)
    B, W = 0, 0
    for i in range (k):
        B += counts[i] * (np.linalg.norm(centroid[i] - c)**2)
        X_i = X[labels == unique_vals[i]]
        W += np.sum(np.linalg.norm(X_i - centroid[i], axis=1)**2)
    if W == 0:
        return np.inf
    return (B/(k - 1))/(W/(n - k))
