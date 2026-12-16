import numpy as np


def focal_loss(logits, labels, gamma=2.0):
    """Compute focal loss for binary classification.

    Args:
        logits: Predicted logits, same shape as labels.
        labels: Ground truth labels (0 or 1), same shape as logits.
        gamma: Focusing parameter (gamma >= 0).

    Returns:
        Scalar loss value.

    Raises:
        ValueError: If shapes don't match or gamma < 0.
    """
    if logits.shape != labels.shape or gamma < 0:
        raise ValueError()
    if not np.all(np.isin(labels, [0, 1])):
        raise ValueError()
    n = len(labels)
    p = 1 / (1 + np.exp(-logits))
    p_t = np.where(labels == 1, p, 1 - p)
    loss = -((1 - p_t) ** gamma) * np.log(p_t)
    return np.mean(loss)
