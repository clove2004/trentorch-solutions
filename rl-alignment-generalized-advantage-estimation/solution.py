import numpy as np


def td_residuals(rewards: np.ndarray, values: np.ndarray, next_values: np.ndarray, dones: np.ndarray, gamma: float) -> np.ndarray:
    """
    The one-step TD (temporal-difference) residual at each timestep:
    delta[t] = reward[t] + gamma * next_value[t] * (1 - done[t]) -
    value[t]. Positive when the outcome was better than the value
    function predicted; negative when worse. `(1 - done[t])` zeroes
    out the bootstrap term at an episode's final step, since there's
    no valid "next state" to bootstrap from there.
    """
    delta = np.zeros(len(rewards))
    for t in range (len(rewards)):
        delta[t] = rewards[t] + gamma * next_values[t] * (1 - dones[t]) - values[t]
    return delta


def generalized_advantage_estimation(
    rewards: np.ndarray, values: np.ndarray, next_values: np.ndarray, dones: np.ndarray, gamma: float, lam: float
) -> np.ndarray:
    """
    GAE (Schulman et al., 2016): an exponentially-weighted average of
    TD residuals looking further and further into the future,
    computed efficiently via ONE backward recursive pass:
    advantage[t] = delta[t] + gamma * lam * (1 - done[t]) *
    advantage[t+1] (with advantage past the end treated as 0).
    `lam=0` reduces to the plain one-step TD residual; `lam=1` reduces
    to the full Monte-Carlo advantage (discounted return minus value).
    """
    delta = td_residuals(rewards, values, next_values, dones, gamma)
    n = len(rewards)
    advantage = np.zeros(n)
    advantage[n - 1] = delta[n - 1]
    for i in range (n - 2, -1, -1):
        advantage[i] = delta[i] + gamma * lam * (1 - dones[i]) * advantage[i+1]
    return advantage
