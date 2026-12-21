import numpy as np


def discounted_returns(rewards: np.ndarray, gamma: float, dones: np.ndarray) -> np.ndarray:
    """
    The REINFORCE return at each timestep t: the sum of all rewards
    from t onward, each discounted by gamma^k (k steps into the
    future), reset to zero whenever an episode boundary (`dones[t]`)
    is crossed. Computed efficiently via a single backward pass:
    G[t] = rewards[t] + gamma * (1 - dones[t]) * G[t+1].
    """
    n = len(rewards)
    g = np.zeros(n)
    g[n - 1] = rewards[n - 1]
    for i in range (n - 2, -1, -1):
        g[i] = rewards[i] + gamma * (1 - dones[i]) * g[i+1]
    return g


def policy_gradient_loss(log_probs: np.ndarray, advantages: np.ndarray) -> float:
    """
    The basic REINFORCE policy-gradient loss: -mean(log_prob *
    advantage) -- pushes UP the log-probability of actions with a
    positive advantage (better than expected) and DOWN actions with a
    negative advantage, exactly the same shape GRPO's loss uses, just
    with `advantages` here potentially being raw discounted_returns
    (no baseline subtraction) rather than a group-normalized advantage.
    """
    return -np.mean(log_probs * advantages)
