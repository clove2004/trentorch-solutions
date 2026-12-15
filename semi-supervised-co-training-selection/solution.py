import numpy as np


def pick_pseudo_labels(
    conf_a: np.ndarray,
    pred_a: np.ndarray,
    conf_b: np.ndarray,
    pred_b: np.ndarray,
    threshold: float,
):
    """
    Return (indices, labels) for points where at least one view has confidence
    >= threshold. Skip points where both views are confident and disagree.
    Raise ValueError for length mismatches, invalid threshold, or confidences
    outside [0, 1].
    """
    conf_a = np.asarray(conf_a)
    pred_a = np.asarray(pred_a)
    conf_b = np.asarray(conf_b)
    pred_b = np.asarray(pred_b)
    con_a = conf_a >= threshold
    con_b = conf_b >= threshold
    n = len(con_a)
    if len(con_b) != n or len(pred_a) != n or len(pred_b) != n or not (0 < threshold <= 1):
        raise ValueError()
    if (not np.all(np.isfinite(conf_a)) or not np.all(np.isfinite(conf_b)) or np.any((conf_a < 0) | (conf_a > 1)) or np.any((conf_b < 0) | (conf_b > 1))):
        raise ValueError()
    indices = []
    labels = []
    for i in range (n):
        if con_a[i] == True and con_b[i] == False:
            indices.append(i)
            labels.append(pred_a[i])
        elif con_a[i] == False and con_b[i] == True:
            indices.append(i)
            labels.append(pred_b[i])
        elif con_a[i] == True and con_b[i] == True and pred_a[i] == pred_b[i]:
            indices.append(i)
            labels.append(pred_b[i])
    return np.asarray(indices), np.asarray(labels)
