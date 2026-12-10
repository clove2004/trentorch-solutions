import numpy as np


def train_linear_regression(
    input: np.ndarray,
    target: np.ndarray,
    lr: float,
    epochs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    input:  shape (batch_size, in_features)
    target: shape (batch_size,), one target value per sample
    lr: learning rate
    epochs: number of full-batch gradient-descent steps

    Returns:
        weight: shape (1, in_features)
        bias: shape (1,)
    """
    # TODO: Initialize weight to zeros (1, in_features), bias to zeros (1,).
    # Reshape target to (batch_size, 1) once, up front.
    # Repeat for `epochs` iterations:
    #   1. Compute gradients with mse_gradient()
    #   2. Update weight, bias with gd_step()
    # Reuse those functions -- don't reimplement their logic here.
    batch_size, in_features = input.shape
    target = target.reshape(batch_size, 1)
    weight = np.zeros((1, in_features), dtype=float)
    bias = np.zeros((1,), dtype=float)
    for _ in range (epochs):
        grad_weight, grad_bias = mse_gradient(input, weight, bias, target)
        weight, bias = gd_step(weight, bias, grad_weight, grad_bias, lr)
    return weight, bias
