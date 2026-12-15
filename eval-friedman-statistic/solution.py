import numpy as np


def friedman_statistic(scores: np.ndarray) -> float:
    """
    chi2_F for an (N, k) score matrix (higher is better), ranks 1 = best with
    average ranks for ties, and chi2 = 12 / (N k (k + 1)) * sum_j R_j^2 - 3 N (k + 1),
    where R_j is the rank sum of column j. Raise ValueError for bad shapes or
    non-finite scores.
    """
    scores = np.asarray(scores)

    if not np.all(np.isfinite(scores)):
        raise ValueError()
    if scores.ndim != 2:
        raise ValueError()
    n, k = scores.shape
    if n < 1 or k < 2:
        raise ValueError()
    def build_rank(t):
        score_cur = scores[t].copy()
        indexed_scores = sorted(enumerate(score_cur),key=lambda x: x[1])
        rank = np.zeros(k)
        for i in range (k):
            rank[indexed_scores[i][0]] = i + 1
        i = 0
        while i < k:
            j = i + 1
            while (j < k and indexed_scores[j][1] == indexed_scores[i][1]):
                j += 1
            if j - i > 1:
                avg_rank = ((i + 1) + j) / 2
                for v in range(i, j):
                    rank[indexed_scores[v][0]] = avg_rank
            i = j
        return rank
    r = np.zeros((n, k))
    for i in range (n):
        r[i] = build_rank(i)
    R = np.sum(r, axis=0)
    sum_R_sq = np.sum(R*R)
    return (12/(n*k*(k + 1)))*sum_R_sq - 3*n*(k + 1)
