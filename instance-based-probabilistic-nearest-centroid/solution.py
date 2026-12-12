import numpy as np


def nearest_centroid_fit(input: np.ndarray, labels: np.ndarray) -> dict:
    """
    Returns a dict: {"classes": array (n_classes,), "centroids": array
    (n_classes, n_features)}, one centroid (the mean of that class's
    training rows) per class, in the same order as "classes".
    """
    # TODO: For each distinct class, average its rows of input.
    unique_vals, counts = np.unique(labels, return_counts=True)
    classes = unique_vals
    n_classes, n_features = len(classes), input.shape[1]
    centroids = np.zeros((n_classes, n_features))
    for i in range (n_classes):
        centroids[i] = np.mean(input[labels == classes[i]], axis=0)
    return {
        "classes": classes,
        "centroids": centroids
    }

def nearest_centroid_predict(model: dict, queries: np.ndarray) -> np.ndarray:
    """
    Returns:
        shape (n_queries,): the class whose centroid is closest
        (Euclidean distance) to each query.
    """
    # TODO: Reuse 01-knn's pairwise_distances between the centroids and
    # queries, then for each query pick the class of the nearest one
    # (np.argmin along the centroid axis).
    dist = pairwise_distances(model["centroids"], queries)
    classes = model["classes"]
    n_queries = len(queries)
    ans = np.zeros((n_queries,), dtype=classes.dtype)
    for i in range (n_queries):
        ans[i] = classes[np.argmin(dist[i])]
    return ans
