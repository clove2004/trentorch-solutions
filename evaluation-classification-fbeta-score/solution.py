import numpy as np


def fbeta_score(y_true: np.ndarray, y_pred: np.ndarray, beta: float = 1.0, positive=1) -> float:
    """
    (1 + beta^2) * P * R / (beta^2 * P + R) for the positive class.
    Precision and recall default to 0.0 when undefined. Returns 0.0 when
    the denominator is zero. Raises ValueError when beta <= 0.
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if beta <= 0 or len(y_pred) != len(y_true):
        raise ValueError()
    TP = np.sum((y_pred == y_true) & (y_true == positive))
    all_pred_P = np.sum(y_pred == positive)
    all_true_P = np.sum(y_true == positive)

    precision = TP / all_pred_P if all_pred_P != 0 else 0
    recall = TP / all_true_P if all_true_P != 0 else 0
    if ((beta**2)*precision + recall) == 0:
        return 0.0
    return (1 + beta**2)*precision*recall/((beta**2)*precision + recall)
