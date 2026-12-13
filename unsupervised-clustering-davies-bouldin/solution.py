import numpy as np


def davies_bouldin_index(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Mean over clusters of the worst (S_i + S_j) / d(c_i, c_j) ratio.
    Lower is better. Raises ValueError when there are fewer than two clusters.
    """
    centroids = []
    scatters = []
    unique_val = np.unique(labels)
    k = len(unique_val)
    if k < 2:
        raise ValueError()
    for cluster_id in unique_val:
        points = X[labels == cluster_id]
        c = np.mean(points, axis=0)
        centroids.append(c)
        scatters.append(np.mean(np.linalg.norm(points - c, axis=1)))
    centroids = np.array(centroids)
    scatters = np.array(scatters)
    
    R = np.zeros((k, k))
    for i in range(k):
        for j in range (k):
            if i != j:
                R[i][j] = (scatters[i] + scatters[j])/np.linalg.norm(centroids[i] - centroids[j])

    max_r = np.max(R, axis=1)
    return np.mean(max_r)
