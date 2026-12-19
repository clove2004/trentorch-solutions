import numpy as np


def pool_sentence(hidden: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    """Pool (B, T, d) token states to (B, d) using only real tokens; modes 'cls', 'mean', 'max'."""
    # TODO
    B, T, d = hidden.shape
    m = mask[:, :, None] # (B, T, 1)
    if mode == 'cls':
        return hidden[:, 0, :]
    elif mode == 'mean':
        masked_sum = np.sum(m * hidden, axis=1)
        counts = np.sum(m, axis=1)
        return masked_sum / counts
    elif mode == 'max':
        neg_inf = np.where(m == 1, hidden, -np.inf)
        return np.max(neg_inf, axis=1)
    else:
        raise ValueError()
