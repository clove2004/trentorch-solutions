import numpy as np


def relief_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Return one Relief weight per feature for the 2-D array X and labels y.
    Raises ValueError for bad shapes.
    """
    if X.ndim != 2 or X.shape[0] < 2 or len(y) != X.shape[0]:
        raise ValueError()
        
    n, d = X.shape
    w = np.zeros(d)
    min_vals = np.min(X, axis=0)
    max_vals = np.max(X, axis=0)
    ranges = max_vals - min_vals
    ranges[ranges == 0] = 1.0
    
    for i in range (n):
        check_hit = []
        check_miss = []
        for j in range (n):
            if y[i] == y[j] and i != j:
                check_hit.append(j)
            if y[i] != y[j]:
                check_miss.append(j)
        if len(check_hit) == 0 or len(check_miss) == 0:
            continue 
        distsq_hit = np.sum((X[check_hit] - X[i])**2, axis=1)
        id_hit = check_hit[np.argmin(distsq_hit)]
        
        distsq_miss = np.sum((X[check_miss] - X[i])**2, axis=1)
        id_miss = check_miss[np.argmin(distsq_miss)]
        for j in range (d):
            diff_miss = np.abs(X[i, j] - X[id_miss, j])
            diff_hit = np.abs(X[i, j] - X[id_hit, j])
            w[j] += (diff_miss - diff_hit) / ranges[j]
    return w/n
