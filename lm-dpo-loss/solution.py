import numpy as np


def dpo_implicit_reward(pi_logp: np.ndarray, ref_logp: np.ndarray, beta: float) -> np.ndarray:
    """beta * (pi_logp - ref_logp)."""
    pi_logp = np.asarray(pi_logp)
    ref_logp = np.asarray(ref_logp)
    return beta * (pi_logp - ref_logp)


def dpo_loss(pi_chosen: np.ndarray, pi_rejected: np.ndarray, ref_chosen: np.ndarray, ref_rejected: np.ndarray, beta: float) -> float:
    """Mean DPO loss over the pairs."""
    d = dpo_implicit_reward(pi_chosen, ref_chosen, beta) -dpo_implicit_reward(pi_rejected, ref_rejected, beta)
    return np.mean(np.logaddexp(0, -d))
