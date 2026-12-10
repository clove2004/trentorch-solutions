import numpy as np


def ridge_regression_closed_form(
    input: np.ndarray, target: np.ndarray, alpha: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    `Stretch: L2 Regularization (Ridge)` derived ridge's GRADIENT for
    use with gradient descent. Ridge regression also has a closed
    form, a small modification of `Linear Regression: closed form
    (Normal Equation)`'s own formula:

        theta = (X^T @ X + alpha * I) @ X^T @ y

    where `I` is the identity matrix EXCEPT with a `0` in the last
    diagonal entry, corresponding to the bias term, which is
    conventionally never regularized (see Theory for why).
    """
    X = np.asarray(input, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64).reshape(-1, 1)

    n_samples, in_features = X.shape
    A = np.column_stack([X, np.ones(n_samples, dtype=np.float64)])
    I = np.eye(in_features + 1, dtype=np.float64)
    I[-1][-1] = 0.0
    theta = np.linalg.pinv(A.T @ A + alpha*I) @ A.T @ y 
    weight = theta[:in_features].reshape(1, in_features)
    bias = theta[in_features:].reshape(1,)
    return weight, bias
