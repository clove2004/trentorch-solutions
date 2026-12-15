import numpy as np


def viterbi(pi: np.ndarray, A: np.ndarray, B: np.ndarray, obs):
    """
    Most likely state path for an HMM. Returns (path, prob) where path is a list
    of T state indices and prob is p(path, obs). Raise ValueError for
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
    dp = np.zeros((T, K))
    back_pointer = np.zeros((T, K), dtype=int)
    for i in range (K):
        dp[0][i] += pi[i] * B[i][obs[0]]
    for i in range (1, T):
        for j_2 in range (K):
            best_prob, best_point = -np.inf, None
            for j_1 in range (K):
                if dp[i-1][j_1]*A[j_1][j_2] > best_prob:
                    best_prob = dp[i-1][j_1]*A[j_1][j_2]
                    best_point = j_1
            dp[i][j_2] = best_prob * B[j_2][obs[i]]
            back_pointer[i][j_2] = best_point
    prob_ans = np.max(dp[T - 1])
    track = [np.argmax(dp[T - 1])]
    for i in range(T - 1, 0, -1):
        track.append(int(back_pointer[i, track[-1]]))
    track.reverse()
    return track, prob_ans
