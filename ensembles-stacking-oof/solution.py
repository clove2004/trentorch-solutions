import numpy as np


def oof_predictions(model_fn, X: np.ndarray, y: np.ndarray, n_splits: int = 3) -> np.ndarray:
    """
    Out-of-fold predictions using contiguous blocks. model_fn(X_train, y_train,
    X_test) returns predictions for X_test. Raises ValueError when n_splits is
    outside 2..n.
    """
    n = len(y)
    X = np.asarray(X)
    y = np.asarray(y)
    if n_splits < 2 or n_splits > n:
        raise ValueError()
    step = (n + n_splits - 1)//n_splits
    ans = np.zeros(n)
    for start in range (0, n, step):
        end = min(start + step, n)
        train = []
        test = []
        for i in range (n):
            if i < start or i >= end:
                train.append(i)
            else:
                test.append(i)
        ans[test] = model_fn(X[train], y[train], X[test])
    return ans

def stacking_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Least-squares weights (no intercept) combining the columns of P to fit y.
    Raises ValueError when P and y have different numbers of rows.
    """
    return np.linalg.lstsq(P, y, rcond=None)[0]
