import numpy as np


def cluster_distance(points_a: np.ndarray, points_b: np.ndarray, linkage: str) -> float:
    """
    points_a, points_b: two groups of rows (two clusters' worth of points).
    linkage: 'single' (closest pair), 'complete' (farthest pair), or
    'average' (mean of every pair) between the two groups.
    """
    # TODO: Reuse 01-knn's pairwise_distances between points_a and
    # points_b, then min/max/mean the whole matrix depending on linkage.
    # Raise ValueError for anything else.
    dists = pairwise_distances(points_a, points_b)
    if linkage == "single":
        return np.min(dists)
    elif linkage == "complete":
        return np.max(dists)
    elif linkage == "average":
        return np.mean(dists)
    else:
        raise ValueError()


def agglomerative_fit(input: np.ndarray, n_clusters: int, linkage: str = "single") -> np.ndarray:
    """
    Returns:
        shape (n_samples,): a cluster id (0..n_clusters-1) per sample.
    """
    # TODO: Start with every sample as its own singleton cluster.
    # Repeat until only n_clusters clusters remain: find the pair of
    # clusters with the smallest cluster_distance(), merge them into
    # one (concatenate their member indices), remove the old pair.
    # Finally assign each sample the id of whichever final cluster it
    # ended up in.
    n = len(input)
    clusters = [[i] for i in range (n)]
    for _ in range (n - n_clusters):
        best_i, best_j, best_score = -1, -1, np.inf
        for i in range (len(clusters)):
            for j in range(i + 1, len(clusters)):
                if i != j:
                    score = cluster_distance(input[clusters[i]], input[clusters[j]], linkage)
                    if score < best_score:
                        best_score = score
                        best_i = i
                        best_j = j
        clusters[best_i].extend(clusters[best_j])
        clusters.pop(best_j)
    labels = np.zeros(n, dtype=int)
    for i in range(len(clusters)):
        labels[clusters[i]] = i
    return labels
