import numpy as np


def bce_loss(p: np.ndarray, y: np.ndarray) -> float:
    """
    p: predicted probabilities, shape (n_samples,)
    y: true labels (0 or 1), shape (n_samples,)
    Returns a single scalar.
    """
    # TODO: Implement Binary Cross-Entropy, as derived in Theory.
    # Clip p away from exactly 0 or 1 before taking a log, and return
    # a plain Python float, not a NumPy scalar.
    mn = 10**(-12)
    p_safe = np.clip(p, mn, 1 - mn)
    loss = -np.mean(y*np.log(p_safe) + (1 - y)*np.log(1 - p_safe))
    return loss
