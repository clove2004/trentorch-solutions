import numpy as np


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """
    Area under the precision-recall step curve for binary labels, with
    higher scores meaning more likely positive. Ties are evaluated as one
    threshold. Raises ValueError on length mismatch or when there are no
    positives.
    """
    scores = np.asarray(scores)
    y_true = np.asarray(y_true)
    if len(scores) != len(y_true):
        raise ValueError()
    if np.sum(y_true == 1) == 0:
        raise ValueError()
    unique_val = np.unique(scores)[::-1]
    R_prev = 0.0
    AP = 0
    for score in unique_val:
        y_pred = scores >= score
        TP = np.sum((y_true == 1) & (y_pred == 1))
        FP = np.sum((y_true == 0) & (y_pred == 1))
        FN = np.sum((y_true == 1) & (y_pred == 0))
        precision = TP/(TP + FP)
        recall = TP/(TP + FN)
        AP += (recall - R_prev) * precision
        R_prev = recall
    return AP
