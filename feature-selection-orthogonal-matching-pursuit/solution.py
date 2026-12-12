import numpy as np


def omp(D: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """
    Orthogonal matching pursuit: return a length-d coefficient vector with at
    most k nonzero entries such that D @ x approximates y. Raises ValueError
    for a shape mismatch or k outside 0..d.
    """
    n_samples, d = D.shape
    if k == 0: 
        return np.zeros(d)
    if not (0 <= k <= d):
        raise ValueError()
    supports = []
    residual = y.copy()
    w = None
    for _ in range (k):
        c = np.sum(D.T * residual.reshape(1, -1), axis=1) # (d, )
        c = np.abs(c)
        for id in supports:
            c[id] = -np.inf
        fea = np.argmax(c)
        supports.append(fea)
        w = np.linalg.lstsq(D[:, supports], y)[0]
        y_pred = D[:, supports] @ w
        residual = y - y_pred
    x = np.zeros(d)
    x[supports] = w
    return x
