import numpy as np


def normalized_mutual_information(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    MI / ((H(true) + H(pred)) / 2), in [0, 1]. Returns 1.0 when both
    labelings have a single cluster. Raises ValueError on length mismatch.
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
    pij = nij/N
    pi = np.sum(pij, axis=1)
    pj = np.sum(pij, axis=0)
    MI = 0.0
    for i in range (k_true):
        for j in range (k_pred):
            if pij[i][j] == 0:
                continue 
            MI += pij[i][j] * np.log(pij[i][j]/(pi[i] * pj[j]))
    H_U = -np.sum(pi * np.log(pi))
    H_V = -np.sum(pj * np.log(pj))
    if (H_U + H_V) == 0:
        return 1.0
    NMI = MI / (0.5*(H_U + H_V))
    return NMI
