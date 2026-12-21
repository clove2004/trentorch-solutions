import numpy as np


def reward_model_loss(r_chosen: np.ndarray, r_rejected: np.ndarray) -> float:
    """Mean Bradley-Terry loss: -log sigmoid(r_chosen - r_rejected)."""
    loss = []
    for i in range (len(r_chosen)):
        loss.append(np.logaddexp(0, -(r_chosen[i] - r_rejected[i])))
    return np.mean(loss)


def preference_accuracy(r_chosen: np.ndarray, r_rejected: np.ndarray) -> float:
    """Fraction of pairs where the chosen reward is strictly higher."""
    mask = r_chosen > r_rejected
    return np.mean(mask)
