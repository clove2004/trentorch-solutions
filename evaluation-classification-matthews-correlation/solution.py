import numpy as np


def matthews_corrcoef(y_true: np.ndarray, y_pred: np.ndarray, positive=1) -> float:
    """
    Matthews correlation coefficient for binary labels, with `positive` as
    the positive class. Returns 0.0 when any marginal total is zero.
    Raises ValueError on length mismatch.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_pred) != len(y_true):
        raise ValueError()
    TP = np.sum((y_true == y_pred) & (y_pred == positive))
    TN = np.sum((y_true == y_pred) & (y_pred != positive))
    FP = np.sum((y_true != y_pred) & (y_pred == positive))
    FN = np.sum((y_true != y_pred) & (y_pred != positive))
    if (TP + FP)*(TP + FN)*(TN + FP)*(TN + FN) == 0:
        return 0.0
    return (TP*TN - FP*FN)/np.sqrt((TP + FP)*(TP + FN)*(TN + FP)*(TN + FN))
