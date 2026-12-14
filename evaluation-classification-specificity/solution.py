import numpy as np


def specificity(y_true: np.ndarray, y_pred: np.ndarray, positive=1) -> float:
    """
    TN / (TN + FP), treating `positive` as the positive class and every
    other label as negative. Returns 0.0 when there are no negatives.
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if len(y_pred) != len(y_true):
        raise ValueError()
    neg = np.sum(y_true != positive)
    true_neg = np.sum((y_true != positive) & (y_pred != positive))
    if neg == 0:
        return 0.0
    return true_neg/neg
