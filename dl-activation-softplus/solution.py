import numpy as np


def softplus(x, beta=1.0):
    """Compute softplus activation, smooth approximation to ReLU.

    Args:
        x: Input array of any shape.
        beta: Positive steepness parameter.

    Returns:
        Output array with same shape as x, always positive.
    """
    return (1/beta) * np.log(1 + np.exp(beta*x))
