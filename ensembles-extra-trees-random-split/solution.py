import numpy as np


def extra_tree_split(x: np.ndarray, y: np.ndarray, seed: int):
    """
    Extremely randomized split on one feature. Draws a uniform threshold
    between min and max of x and returns (threshold, gini_gain). Returns
    (None, 0.0) when x is constant. Raises ValueError on length mismatch.
    """
    if len(x) != len(y) or len(x) == 0:
        raise ValueError()
    lo = x.min()
    hi = x.max()
    if lo == hi:
        return None, 0.0
    rng = np.random.default_rng(seed)
    threshold = rng.uniform(lo, hi)
    def gini(label_x):
        unique_val, counts = np.unique(label_x, return_counts=True)
        n = len(label_x)
        if n == 0:
            return 0.0
        probs = counts / n
        return 1.0 - np.sum(probs**2)
    y_L = y[x <= threshold]
    y_R = y[x > threshold]
    n_L, n_R = len(y_L), len(y_R)
    n = len(y)
    return threshold, gini(y) - (n_L/n)*gini(y_L) - (n_R/n)*gini(y_R)
