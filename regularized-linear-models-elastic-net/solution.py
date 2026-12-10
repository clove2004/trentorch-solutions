
import numpy as np

from _load import load_solution

soft_threshold = load_solution("regularized-linear-models-lasso-regression").soft_threshold


def elastic_net_coordinate_descent(
    input: np.ndarray,
    target: np.ndarray,
    alpha: float = 1.0,
    l1_ratio: float = 0.5,
    epochs: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Elastic Net combines Ridge's L2 penalty and Lasso's L1 penalty in
    one loss, `l1_ratio` (in [0, 1]) controls the mix: l1_ratio=1.0 is
    pure Lasso, l1_ratio=0.0 is pure Ridge.

    Reuses Lasso's own coordinate descent structure and its
    soft_threshold building block (already provided above), with one
    change: the single-coordinate update also divides by an extra
    L2-penalty term, exactly like Ridge's own extra term.

    Returns (weight, bias) in the same shapes the other regression
    questions in this curriculum use.
    """
    X_mean = np.mean(input, axis=0)
    y_mean = np.mean(target)

    X = input - X_mean
    y = target - y_mean
    n, d = X.shape
    w = np.zeros(d)
    for _ in range (epochs):
        for j in range (d):
            X_j = X[:, j]
            r_j = y - X @ w + X_j*w[j]
            w[j] = soft_threshold(X_j.T @ r_j/n, alpha*l1_ratio)/((X_j.T @ X_j/n) + alpha*(1 - l1_ratio))
    b = y_mean - X_mean @ w
    return w.reshape(1, d), b.reshape(1,)
