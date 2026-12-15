import numpy as np


def state_posteriors(pi: np.ndarray, A: np.ndarray, B: np.ndarray, obs) -> np.ndarray:
    """
    Smoothed posteriors gamma[t, i] = p(s_t = i | obs) via forward-backward.
    Returns a (T, K) array with rows summing to 1. Raise ValueError for
    non-stochastic inputs, out-of-range observations, or an empty sequence.
    """
    pi = np.asarray(pi, dtype=float)
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    obs = np.asarray(obs)
    if pi.ndim != 1:
        raise ValueError()
    K = pi.shape[0]
    if K < 1:
        raise ValueError()
    if A.ndim != 2 or A.shape != (K, K) or B.ndim != 2 or B.shape[0] != K:
        raise ValueError()
    M = B.shape[1]
    if M < 1 or obs.ndim != 1 or obs.size == 0 or np.any(pi < 0) or np.any(A < 0) or np.any(B < 0):
        raise ValueError()
    if not np.isclose(np.sum(pi), 1.0):
        raise ValueError()
    if not np.allclose(np.sum(A, axis=1), 1.0):
        raise ValueError()
    if not np.allclose(np.sum(B, axis=1), 1.0):
        raise ValueError()
    if np.any((obs < 0) | (obs >= M)):
        raise ValueError()
    T = len(obs)
    dp_forward = np.zeros((T, K))
    dp_backward = np.zeros((T, K))
    for i in range (K):
        dp_forward[0][i] += pi[i] * B[i][obs[0]]
        dp_backward[T - 1][i] = 1
    for i in range (1, T):
        for j_2 in range (K):
            for j_1 in range (K):
                dp_forward[i][j_2] += dp_forward[i-1][j_1]*A[j_1][j_2]
            dp_forward[i][j_2] *= B[j_2][obs[i]]
    for t in range (T - 2, -1, -1):
        for i in range (K):
            for j in range (K):
                dp_backward[t][i] += A[i][j] * B[j][obs[t + 1]] * dp_backward[t + 1][j]
                
    unnormalized = dp_forward * dp_backward
    row_sums = np.sum(unnormalized, axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError()
    gamma = unnormalized / row_sums
    return gamma
