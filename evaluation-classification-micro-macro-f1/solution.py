import numpy as np


def f1_micro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    F1 from counts pooled over all classes: 2TP / (2TP + FP + FN).
    Raises ValueError on length mismatch or empty input.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_pred) != len(y_true) or len(y_pred) == 0:
        raise ValueError()
    unique_val = np.unique(y_true)
    TP = FP = FN = 0
    for val in unique_val:
        TP += np.sum((y_true == val) & (y_pred == val))
        FP += np.sum((y_true != val) & (y_pred == val))
        FN += np.sum((y_true == val) & (y_pred != val))
    if (2*TP + FP + FN) == 0:
        return 0.0
    return 2*TP/ (2*TP + FP + FN)


def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean of per-class F1 over the union of labels. A class whose F1
    denominator is zero contributes 0.0.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_pred) != len(y_true) or len(y_pred) == 0:
        raise ValueError()
    unique_val = np.unique(y_true)
    F1 = []
    for val in unique_val:
        TP = np.sum((y_true == val) & (y_pred == val))
        FP = np.sum((y_true != val) & (y_pred == val))
        FN = np.sum((y_true == val) & (y_pred != val))
        if (2*TP + FP + FN) == 0:
            F1.append(0.0)
            continue 
        F1.append(2*TP/ (2*TP + FP + FN))
    F1 = np.asarray(F1)
    return np.mean(F1)
