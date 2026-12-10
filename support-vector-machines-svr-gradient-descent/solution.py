import numpy as np

from _load import load_solution

epsilon_insensitive_loss = load_solution("support-vector-machines-epsilon-insensitive-loss").epsilon_insensitive_loss


def svr_objective(
    weight: np.ndarray, bias: float, X: np.ndarray, y: np.ndarray, epsilon: float, lambda_reg: float
) -> float:
    """
    Mean epsilon-insensitive loss of X @ weight + bias against y, plus
    lambda_reg * ||weight||^2.
    """
    r = X @ weight + bias - y
    return np.mean(np.maximum(0, np.abs(r) - epsilon)) + lambda_reg * np.sum(weight*weight)

def svr_gradient(
    weight: np.ndarray, bias: float, X: np.ndarray, y: np.ndarray, epsilon: float, lambda_reg: float
) -> tuple[np.ndarray, float]:
    """
    Gradient of svr_objective. Points inside the tube contribute zero;
    points outside contribute sign(residual).
    """
    r = X @ weight + bias - y
    mask = (np.abs(r) > epsilon).astype(r.dtype)
    s = (mask * np.sign(r)).reshape(-1, 1)
    grad_w = np.mean(s * X, axis=0) + 2*lambda_reg*weight
    grad_b = np.mean(s)
    return grad_w, grad_b

def train_linear_svr(
    X: np.ndarray, y: np.ndarray, lr: float = 0.01, epochs: int = 1000, epsilon: float = 0.1, lambda_reg: float = 0.0
) -> tuple[np.ndarray, float]:
    """
    Plain gradient descent on svr_objective from zero weights and zero bias.
    Returns (weight, bias).
    """
    n, d = X.shape
    weight = np.zeros((d,))
    bias = 0.0
    for _ in range (epochs):
        grad_w, grad_b = svr_gradient(weight,bias,X,y,epsilon,lambda_reg)
        weight -= grad_w*lr
        bias -= grad_b*lr
    return weight, bias
