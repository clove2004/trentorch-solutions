import numpy as np


def group_advantages(rewards: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """(P, G) per-row (r - mean) / (std + eps), population std."""
    rewards = np.asarray(rewards, dtype=float)
    mean = np.mean(rewards, axis=1, keepdims=True)
    std = np.std(rewards, axis=1, keepdims=True)
    return (rewards - mean) / (std + eps)


def clipped_surrogate_loss(ratio: np.ndarray, advantage: np.ndarray, clip_eps: float) -> float:
    """Mean of -min(ratio * A, clip(ratio, 1 - clip_eps, 1 + clip_eps) * A)."""
    ratio = np.asarray(ratio, dtype=float)
    advantage = np.asarray(advantage, dtype=float)
    pA = ratio * advantage
    return -np.mean(np.minimum(pA, advantage * np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)))
