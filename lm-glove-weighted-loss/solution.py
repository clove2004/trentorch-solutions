import numpy as np


def cooccurrence_matrix(token_ids: list[int], V: int, window: int) -> np.ndarray:
    """X[i, j] = sum of 1/distance over co-occurrences of j near i within `window`."""
    # TODO
    n = len(token_ids)
    X = np.zeros((V, V))
    for i in range (n):
        left = max(0, i - window)
        right = min(i + window, n - 1)
        for j in range (left, right + 1):
            if j != i:
                X[token_ids[i], token_ids[j]] += 1 / np.abs(i - j)
    return X


def glove_weight(x, x_max: float, alpha: float) -> np.ndarray:
    """(x / x_max) ** alpha below x_max, 1 at or above it."""
    # TODO
    x = np.asarray(x)
    return np.where(x < x_max, (x/x_max)**alpha, 1)


def glove_loss(W, W_tilde, b, b_tilde, X, x_max: float, alpha: float) -> float:
    """Weighted squared error to log co-occurrence over pairs with X > 0."""
    # TODO
    pred = W @ W_tilde.T + b[:, None] + b_tilde[None, :]  # (V, V)
    X_cur = X[X > 0]
    pred_cur = pred[X > 0]
    weight = glove_weight(X_cur, x_max, alpha)
    return np.sum(weight * (pred_cur - np.log(X_cur))**2)
