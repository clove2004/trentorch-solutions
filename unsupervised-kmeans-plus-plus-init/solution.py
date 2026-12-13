import numpy as np


def kmeans_plus_plus_init(X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """
    Pick k starting centers from the rows of X with the k-means++ rule.
    Returns a (k, d) array. Raises ValueError unless 1 <= k <= n.
    """
    X = np.asarray(X)
    n_samples, n_features = X.shape
    if not (1 <= k <= n_samples):
        raise ValueError()
    rng = np.random.default_rng(seed)
    first_idx = rng.integers(0, n_samples)
    center = [X[first_idx]]
    vis = np.zeros(n_samples, dtype=bool)
    vis[first_idx] = True
    for _ in range (1, k):
        centers_arr = np.asarray(center)

        # (n, n_center)
        dists = np.sum((X[:, None, :] - centers_arr[None, :, :])**2, axis=2)
        min_dists = np.min(dists, axis=1)
        sums = np.sum(min_dists)
        if sums == 0:
            next_idx = rng.choice(np.where(~vis)[0])
            vis[next_idx] = True
            center.append(X[next_idx])
        else:
            P = min_dists / sums
            next_idx = rng.choice(n_samples, p=P)
            vis[next_idx] = True
            center.append(X[next_idx])
    return np.asarray(center)
