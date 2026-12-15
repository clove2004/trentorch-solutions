import numpy as np


def seeded_kmeans(X: np.ndarray, seeds: np.ndarray, k: int, iters: int = 100):
    """
    Seeded k-means. seeds[i] is a class in 0..k-1 for seeded points and -1
    otherwise. Returns (labels, centroids). Raise ValueError if a class has no
    seed, a seed is out of range, or shapes are inconsistent.
    """
    X = np.asarray(X)
    labels = seeds.copy()
    labels = np.asarray(labels)
    for lab in labels:
        if lab < -1 or lab >= k:
            raise ValueError()
    if k < 1 or iters < 1 or X.ndim != 2 or labels.ndim != 1 or X.shape[0] != len(labels):
        raise ValueError()
    n, d = X.shape
    centroids = np.zeros((k, d))
    for i in range (k):
        mask = (labels == i)
        S_c = np.sum(mask)
        if S_c == 0:
            raise ValueError()
        centroids[i] = np.sum(X[mask], axis=0)/S_c
    for _ in range (iters):
        dist_sq = np.sum((X[:, None, :] - centroids[None, :, :])**2, axis=2) # (n, k)
        new_labels = np.argmin(dist_sq, axis=1)
        new_labels[seeds != -1] = seeds[seeds != -1]
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for i in range (k):
            mask = (labels == i)
            S_c = np.sum(mask)
            if S_c == 0:
                continue 
            centroids[i] = np.sum(X[mask], axis=0)/S_c
    return labels, centroids
