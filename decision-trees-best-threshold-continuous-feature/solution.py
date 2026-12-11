import numpy as np


def best_threshold(x: np.ndarray, y: np.ndarray) -> tuple:
    """
    x: 1-D float array, one continuous feature value per sample.
    y: 1-D integer array of class labels, same length as x.

    Returns:
        (threshold, gain): the midpoint threshold with the highest
        base-2 information gain, and that gain. (None, 0.0) if x has
        fewer than two distinct values.
    """
    # TODO: Score the midpoint of every consecutive pair of distinct values.
    unique_vals, counts = np.unique(x, return_counts=True)
    if len(unique_vals) < 2:
        return None, 0.0
    def entropy(labels_e):
        unique_vals, counts = np.unique(labels_e, return_counts=True)
        p_c = counts/len(labels_e)
        return -np.sum(p_c * np.log2(p_c))
    best_t, best_gain = None, -np.inf
    entropy_D = entropy(y)
    for i in range (1, len(unique_vals)):
        t = (unique_vals[i] + unique_vals[i - 1])/2
        left_label = y[x <= t]
        right_label = y[x > t]
        gain = entropy_D - (len(left_label)/len(y))*entropy(left_label) - (len(right_label)/len(y))*entropy(right_label)
        if gain > best_gain:
            best_t = t
            best_gain = gain
    return best_t, best_gain
