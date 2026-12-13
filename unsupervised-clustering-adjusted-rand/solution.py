import numpy as np


def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Chance-adjusted agreement between two partitions of the same points.
    1.0 for identical partitions, about 0.0 for random ones, and negative
    when worse than chance. Raises ValueError on length mismatch.
    """
    if len(labels_true) != len(labels_pred):
        raise ValueError()
    unique_true = np.unique(labels_true)
    unique_pred = np.unique(labels_pred)
    N = len(labels_true)
    k_true = len(unique_true)
    k_pred = len(unique_pred)
    nij = np.zeros((k_true, k_pred), dtype=int)
    for i in range (N):
        id_true, id_pred = None, None
        for j in range (k_true):
            if labels_true[i] == unique_true[j]:
                id_true = j
                break
        for j in range (k_pred):
            if labels_pred[i] == unique_pred[j]:
                id_pred = j
                break 
        nij[id_true][id_pred] += 1
    def C2n(a):
        return a*(a - 1)/2
    index = 0
    for i in range (k_true):
        for j in range (k_pred):
            index += C2n(nij[i][j])
    total_pair = C2n(N)
    A = np.sum(nij, axis = 1)
    B = np.sum(nij, axis = 0)
    sum_A = sum_B = 0
    for a in A:
        sum_A += C2n(a)
    for b in B:
        sum_B += C2n(b)
    expected_index = (sum_A * sum_B)/total_pair
    max_index = 0.5*(sum_A + sum_B)
    if max_index == expected_index:
        return 1.0
    return (index - expected_index)/(max_index - expected_index)
