import numpy as np


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    X: (n_samples, n_features) points.
    labels: (n_samples,) cluster ids.

    Returns:
        mean silhouette coefficient (Euclidean), 0.0 if fewer than 2 clusters.
    """
    # TODO: Compute a(i), b(i) and s(i) for every point, then average.
    n_samples, n_features = X.shape
    unique_val = np.unique(labels)
    if len(unique_val) == 1 or len(unique_val) == n_samples:
        return 0.0
    s = np.zeros(n_samples, dtype=float)
    dic = dict()
    for i in range (n_samples):
        if labels[i] not in dic:
            dic[labels[i]] = []
        dic[labels[i]].append(i)
    for i in range (n_samples):
        if len(dic[labels[i]]) == 1:
            s[i] = 0.0
            continue
        ai = np.sum(np.sqrt(np.sum((X[i] - X[dic[labels[i]]]) ** 2, axis=1))) / (len(dic[labels[i]]) - 1)
        bi = np.inf
        for key, val in dic.items():
            if labels[i] == key:
                continue
            c = np.mean(np.sqrt(np.sum((X[i] - X[val]) ** 2, axis=1)))
            if c < bi:
                bi = c
        if max(bi, ai) == 0:
            s[i] = 0
        else:
            s[i] = (bi - ai)/max(bi, ai)
    return float(np.mean(s))
