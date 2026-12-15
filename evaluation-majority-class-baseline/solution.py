import numpy as np


def majority_class_baseline(y_train: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Array of length n_samples filled with the most frequent label in
    y_train. Ties go to the smaller label. Raises ValueError when
    y_train is empty.
    """
    y_train = np.asarray(y_train)
    if len(y_train) == 0:
        raise ValueError()
    unique_vals, counts = np.unique(y_train, return_counts=True)
    c = unique_vals[np.argmax(counts)]
    ans = [c] * n_samples
    return np.asarray(ans, dtype=y_train.dtype)
