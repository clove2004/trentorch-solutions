import numpy as np
from numpy.typing import ArrayLike


def kl_penalized_rewards(logp_policy: ArrayLike, logp_ref: ArrayLike, final_reward: ArrayLike, lengths: ArrayLike, beta: float) -> np.ndarray:
    """(B, T) per-token rewards: KL penalty everywhere valid, plus the final reward on the last valid token."""
    logp_policy = np.asarray(logp_policy, dtype=float)
    logp_ref = np.asarray(logp_ref, dtype=float)
    final_reward = np.asarray(final_reward, dtype=float)
    lengths = np.asarray(lengths, dtype=int)
    B, T = logp_policy.shape
    mask = np.zeros((B, T), dtype=bool)
    for b in range (B):
        for j in range (T):
            if j < lengths[b]:
                mask[b, j] = True
    rewards = -beta * (logp_policy - logp_ref) * mask
    for b in range (B):
        rewards[b, lengths[b] - 1] += final_reward[b]
    return rewards


def mean_kl(logp_policy: ArrayLike, logp_ref: ArrayLike, lengths: np.ndarray) -> float:
    """Mean of (logp_policy - logp_ref) over valid tokens."""
    logp_policy = np.asarray(logp_policy, dtype=float)
    logp_ref = np.asarray(logp_ref, dtype=float)
    lengths = np.asarray(lengths, dtype=int)
    B, T = logp_policy.shape
    mask = np.zeros((B, T), dtype=bool)
    for b in range (B):
        for j in range (T):
            if j < lengths[b]:
                mask[b, j] = True
    return np.sum((logp_policy - logp_ref) * mask) / np.sum(mask)
