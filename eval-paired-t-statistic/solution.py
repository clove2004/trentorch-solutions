import numpy as np


def paired_t_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """
    t = mean(d) / (sd(d) / sqrt(n)) for d = a - b, with sd using n - 1.
    Raise ValueError for mismatched lengths, n < 2, or zero spread in d.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    n = len(a)
    if a.ndim != 1 or b.ndim != 1 or len(b) != n or n < 2:
        raise ValueError()
    d = a - b
    mean_d = np.mean(d)
    std_d = np.std(d, ddof=1)
    if std_d == 0:
        raise ValueError()
    return float(mean_d / (std_d / np.sqrt(n)))
