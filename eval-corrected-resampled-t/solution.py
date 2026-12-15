import numpy as np


def corrected_resampled_t(diffs: np.ndarray, n_train: int, n_test: int) -> float:
    """
    Nadeau-Bengio corrected t: mean(d) / sqrt((1/k + n_test/n_train) * var(d)),
    with var using k - 1. Raise ValueError for k < 2, nonpositive sizes, or zero variance.
    """
    d = np.asarray(diffs)
    k = len(d)
    if k < 2 or n_train <= 0 or n_test <= 0:
        raise ValueError()
    mean = np.mean(d)
    var = np.var(d, ddof=1)
    if var == 0:
        raise ValueError()
    return mean / np.sqrt((1/k + n_test/n_train) * var)
