import numpy as np


def chi2_statistic(x: np.ndarray, y: np.ndarray) -> float:
    """
    Chi-square statistic between a categorical feature x and labels y.
    Raises ValueError for mismatched or empty inputs.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) != len(y) or len(x) == 0 or x.ndim != 1 or y.ndim != 1:
        raise ValueError()
    val_x, counts_x = np.unique(x, return_counts=True)
    val_y, counts_y = np.unique(y, return_counts=True)
    n_x, n_y = len(val_x), len(val_y)
    O = np.zeros((n_x, n_y))
    for i in range (len(x)):
        id_x, id_y = 0, 0
        for k in range (n_x):
            if val_x[k] == x[i]:
                id_x = k
                break 
        for k in range (n_y):
            if val_y[k] == y[i]:
                id_y = k
                break 
        O[id_x][id_y] += 1
    row = np.sum(O, axis=1)
    col = np.sum(O, axis=0)
    E = np.zeros((n_x, n_y))
    for i in range (n_x):
        for j in range (n_y):
            E[i][j] = row[i]*col[j]
    E /= len(x)
    return float(np.sum(((O - E)**2)/E))
