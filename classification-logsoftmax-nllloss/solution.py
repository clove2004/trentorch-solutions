import numpy as np


def log_softmax(Z: np.ndarray) -> np.ndarray:
    """
    log(softmax(Z)), computed directly rather than as np.log(softmax(Z)):
    same math, but avoids ever computing log(a number very close to 0),
    which the naive two-step version does whenever one class's
    probability collapses toward zero.

        log_softmax(Z) = (Z - max(Z)) - log(sum(exp(Z - max(Z))))

    (the same max-shift 06-softmax-cce's own softmax uses, applied one
    level deeper into the log-space computation)
    """
    z_shifted = Z - np.max(Z, axis=-1, keepdims=True)
    return z_shifted - np.log(np.sum(np.exp(z_shifted), axis=-1, keepdims=True))

def nll_loss(log_probs: np.ndarray, y_indices: np.ndarray) -> float:
    """
    Negative log-likelihood: given already-log-space class
    probabilities and integer class indices, index out each row's
    true-class log-probability and average their negatives.

        nll_loss(log_probs, y) = -mean(log_probs[i, y[i]] for each row i)
    """
    indice = np.arange(len(y_indices))
    log_p_true = log_probs[indice, y_indices]
    return -np.mean(log_p_true)
