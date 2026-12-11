import numpy as np


def oblique_split_gain(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    """
    Gini gain of the split X @ w + b <= 0 versus > 0.
    Raise ValueError for shape mismatches or w equal to the zero vector.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    w = np.asarray(w)
    if X.ndim != 2:
        raise ValueError()
    n, d = X.shape
    if w.ndim != 1 or w.shape[0] != d or y.ndim != 1 or y.shape[0] != n or np.all(w == 0):
        raise ValueError()
    s = X @ w + b
    left_labels = y[s <= 0]
    right_labels = y[s > 0]
    n_left = len(left_labels)
    n_right = len(right_labels)
    
    def gini_impurity_cur(labels: np.ndarray) -> float:
        if len(labels) == 0:
            return 0.0
        unique_val, counts = np.unique(labels, return_counts=True)
        n = len(labels)
        gini = 0.0
        for c in counts:
            gini += (c/n)**2
        return 1.0 - gini
    return gini_impurity_cur(y) - (n_left/n)*gini_impurity_cur(left_labels) - (n_right/n)*gini_impurity_cur(right_labels)
