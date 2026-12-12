import numpy as np


def perceptron_train(X: np.ndarray, y: np.ndarray, lr: float = 1.0, epochs: int = 100) -> tuple:
    """
    X: (n_samples, n_features) inputs.
    y: (n_samples,) labels in {0, 1}.

    Returns:
        (w, b): learned weights (float array) and bias (float).
    """
    # TODO: Apply the perceptron update rule sample by sample.
    n_samples, n_features = X.shape
    w = np.zeros((n_features,))
    b = 0.0
    for _ in range (epochs):
        y_pred = np.where((X @ w + b) > 0,  1, 0)
        r = y - y_pred
        w += lr*r@X
        b += lr*np.sum(r)
    return w, b
