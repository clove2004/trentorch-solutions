import numpy as np


def k_medoids(X: np.ndarray, k: int, max_iter: int = 100, seed: int = 0):
    """
    Alternating k-medoids with Euclidean distance. Returns
    (labels, medoid_indices), where medoid_indices are row indices of X.
    Raises ValueError unless 1 <= k <= n.
    """
    n_samples = len(X)
    if not (1 <= k <= n_samples):
        raise ValueError()
    rng = np.random.default_rng(seed)

    medoid_indices = rng.choice(n_samples, k, replace=False)
    labels = np.zeros(n_samples, dtype=int)
    for _ in range (max_iter):
        old_medoids = medoid_indices.copy()
        c = X[medoid_indices]
        # (n_samples, k)
        dists_sq = np.sum((X[:, None, :] - c[None, :, :])**2, axis=2)
        min_id = np.argmin(dists_sq, axis=1)
        labels = min_id.copy()
        for i in range (k):
            val = np.where(labels == i)[0]
            best_id, best_score = None, np.inf
            for id in val:
                score = np.sum((X[val] - X[id:id + 1])**2)
                if score < best_score:
                    best_score = score
                    best_id = id
            medoid_indices[i] = best_id
        if np.array_equal(old_medoids, medoid_indices):
            break
    return labels, medoid_indices
