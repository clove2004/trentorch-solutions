import numpy as np


def fractional_split_gain(x: np.ndarray, y: np.ndarray, threshold: float) -> tuple[float, float]:
    """
    C4.5-style gain for the split x <= threshold when x may contain NaN.
    Returns (gain, p_left). Raise ValueError for mismatched shapes or all-NaN x.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError()
    known_mask = ~np.isnan(x)
    x_known = x[known_mask]
    y_known = y[known_mask]
    if len(x_known) == 0:
        raise ValueError()

    def entropy(labels_e):
        if len(labels_e) == 0:
            return 0.0
        unique_vals, counts = np.unique(labels_e, return_counts=True)
        p_c = counts/len(labels_e)
        return -np.sum(p_c * np.log2(p_c))
    
    left_label = y_known[x_known <= threshold]
    right_label = y_known[x_known > threshold]
    p_left = len(left_label)/len(y_known)
    p_right = len(right_label)/len(y_known)
    gain = entropy(y_known) - p_left*entropy(left_label) - p_right*entropy(right_label)
    gain *= len(y_known)/len(y)
    
    return float(gain), float(p_left)
