import numpy as np


def softmax(Z: np.ndarray) -> np.ndarray:
    """Z: shape (n_samples, n_classes). Rows sum to 1."""
    # TODO: Subtract each row's max before exponentiating for numerical
    # stability, then normalize each row so it sums to 1.
    z_shift = Z - np.max(Z, axis=1, keepdims=True)
    e_z = np.exp(z_shift)
    P = e_z / np.sum(e_z, axis=1, keepdims=True)
    return P

def cce_loss(P: np.ndarray, y_indices: np.ndarray) -> float:
    """P: shape (n_samples, n_classes) from softmax. y_indices: integer class index per sample."""
    # TODO: Pick out each sample's predicted probability for its true
    # class, clip it away from 0, and return the mean negative log as
    # a plain Python float.
    ind = np.arange(len(P)) 
    eps = 10**(-12)
    p_safe = np.clip(P[ind, y_indices], eps, 1.0)
    loss = -np.mean(np.log(p_safe))
    return loss
