import numpy as np


def mean_regressor_baseline(y_train: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Float array of length n_samples filled with the mean of y_train.
    Raises ValueError when y_train is empty.
    """
    y_train = np.asarray(y_train)
    if len(y_train) == 0 or n_samples < 0:
        raise ValueError()
    mean = np.mean(y_train)
    return np.full(n_samples, mean, dtype=float)
