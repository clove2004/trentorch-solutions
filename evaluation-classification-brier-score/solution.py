import numpy as np


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Mean squared difference between predicted probability of class 1 and
    the 0/1 label. Raises ValueError on bad labels, probabilities outside
    [0, 1], or mismatched lengths.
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
    return np.mean((y_prob - y_true)**2)
