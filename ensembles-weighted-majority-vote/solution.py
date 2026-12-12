import numpy as np


def weighted_majority_vote(predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Combine m classifiers' integer predictions (shape (m, n)) with weights
    (length m). Returns the winning label per sample, ties to the smaller
    label. Raises ValueError for negative weights, zero total weight, or a
    shape mismatch.
    """
    m, n = predictions.shape
    if len(weights) != m or np.sum(weights) == 0 or weights.min() < 0:
        raise ValueError()
    ans = np.zeros(n, dtype=predictions.dtype)
    for i in range (n):
        cur = predictions[:, i]
        c = np.zeros(cur.max() + 1, dtype=float)
        for j in range (m):
            c[cur[j]] += weights[j]
        ans[i] = np.argmax(c)
    return ans
