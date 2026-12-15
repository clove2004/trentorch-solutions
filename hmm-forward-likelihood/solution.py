import numpy as np


def forward_likelihood(pi: np.ndarray, A: np.ndarray, B: np.ndarray, obs) -> float:
    """
    p(obs) for an HMM with initial pi (K,), transitions A (K, K), emissions B (K, M).
    Raise ValueError for non-stochastic inputs, out-of-range observations,
    empty sequences, or shape mismatches.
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
    dp = np.zeros((T, K))
    for i in range (K):
        dp[0][i] += pi[i] * B[i][obs[0]]
    for i in range (1, T):
        for j_2 in range (K):
            for j_1 in range (K):
                dp[i][j_2] += dp[i-1][j_1]*A[j_1][j_2]
            dp[i][j_2] *= B[j_2][obs[i]]
    return np.sum(dp[T - 1])
