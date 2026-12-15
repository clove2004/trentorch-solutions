import numpy as np


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    """
    Binary cross-entropy of predicted probabilities for class 1.
    Probabilities are clipped to [eps, 1 - eps]. Raises ValueError on
    bad labels, probabilities outside [0, 1], or mismatched lengths.
    """
    y_true = np.asarray(y_true)
    y_prob = np.array(y_prob, dtype=float, copy=True)
    if len(y_true) != len(y_prob) or len(y_true) == 0:
        raise ValueError()
    for i in range (len(y_prob)):
        if y_true[i] not in (0, 1):
            raise ValueError()
        if y_prob[i] < 0.0 or y_prob[i] > 1.0:
            raise ValueError()
        y_prob[i] = max(y_prob[i], eps)
        y_prob[i] = min(y_prob[i], 1 - eps)

    return -np.mean(y_true*np.log(y_prob) + (1 - y_true)*np.log(1 - y_prob))
