import numpy as np


def auc_rank(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    ROC AUC via the Mann-Whitney rank statistic with tied ranks averaged.
    Raise ValueError for mismatched lengths, labels outside {0, 1}, or a missing class.
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    if len(scores) != len(labels) or len(scores) == 0:
        raise ValueError()
    for lbl in labels:
        if lbl not in (0, 1):
            raise ValueError()
    n_pos = np.sum(labels == 1)
    n_neg = np.sum(labels == 0)
    if n_pos == 0 or n_neg == 0:
        raise ValueError()
    indexed_scores = sorted(enumerate(scores),key=lambda x: x[1])
    n = n_pos + n_neg
    rank = np.zeros(n)
    for i in range (n):
        rank[indexed_scores[i][0]] = i + 1
    i = 0
    while i < n:
        j = i + 1
        while (j < n and indexed_scores[j][1] == indexed_scores[i][1]):
            j += 1
        if j - i > 1:
            avg_rank = ((i + 1) + j) / 2
            for k in range(i, j):
                rank[indexed_scores[k][0]] = avg_rank
        i = j
        
    mask = (labels == 1)
    R_pos = np.sum(rank[labels == 1])
    AUC = (R_pos - n_pos*(n_pos + 1)/2)/(n_pos*n_neg)
    return AUC
