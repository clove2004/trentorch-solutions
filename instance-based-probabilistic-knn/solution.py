import numpy as np


def pairwise_distances(input: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """
    input:   shape (n_samples, n_features)
    queries: shape (n_queries, n_features)

    Returns:
        shape (n_queries, n_samples): Euclidean distance from every
        query point to every training point.
    """
    # TODO: Broadcast queries against input (queries[:, None, :] minus
    # input[None, :, :] gives shape (n_queries, n_samples, n_features)),
    # square, sum over the last axis, then sqrt.
    input = np.asarray(input)
    queries = np.asarray(queries)
    br = queries[:, None, :] - input[None, :, :]
    return np.sqrt(np.sum(br*br, axis=-1))


def knn_predict(input: np.ndarray, labels: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """
    Returns:
        shape (n_queries,): the majority class among each query's k
        nearest training points (by Euclidean distance). Ties broken
        by the lower class label.
    """
    # TODO: pairwise_distances(), then for each query take the k
    # smallest distances (np.argsort, then the first k columns), look
    # up those neighbors' labels, and take the majority vote (same
    # np.unique + argmax pattern as random_forest_predict).
    input = np.asarray(input)
    queries = np.asarray(queries)
    labels = np.asarray(labels)
    dist = pairwise_distances(input, queries)
    n_queries = len(queries)
    ans = np.zeros((n_queries,), dtype=labels.dtype)
    for i in range (n_queries):
        id_k = np.argsort(dist[i])[:k]
        labels_k = labels[id_k]
        unique_val, counts = np.unique(labels_k, return_counts=True)
        ans[i] = unique_val[np.argmax(counts)]
    return ans
