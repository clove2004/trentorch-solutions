import numpy as np


def selu(x):
    """Compute SELU activation with self-normalizing properties.

    Args:
        x: Input array of any shape.

    Returns:
        Output array with same shape as x.
    """
    alpha = 1.6733
    scale = 1.0507
    return scale * np.where(x > 0,x,alpha*np.expm1(x))
