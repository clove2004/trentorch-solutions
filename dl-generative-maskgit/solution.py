import numpy as np


def maskgit_loss(logits, targets, mask):
    """Compute MaskGIT loss.

    Args:
        logits: Model logits, shape (N, L, V).
        targets: Target token indices, shape (N, L).
        mask: Binary mask (1 for positions to predict), shape (N, L).

    Returns:
        Scalar loss.
    """
    scale_logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp_scale_logits = np.exp(scale_logits)
    probs = exp_scale_logits / np.sum(exp_scale_logits, axis=-1, keepdims=True)
    N, L, V = logits.shape
    CE = np.zeros((N, L))
    for i in range (N):
        for j in range (L):
            CE[i, j] = -np.log(probs[i, j, targets[i, j]])
    return np.sum(CE * mask)
