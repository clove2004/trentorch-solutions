import numpy as np


def adadelta_step(
    param,
    grad,
    square_avg,
    acc_delta,
    lr,
    rho,
    eps,
):
    """Apply one Adadelta optimization step.

    The function maintains an exponential moving average of squared
    gradients and an exponential moving average of squared updates.

    Args:
        param: Parameter array.
        grad: Gradient array with the same shape as param.
        square_avg: Moving average of squared gradients.
        acc_delta: Moving average of squared parameter updates.
        lr: Positive learning rate.
        rho: Decay factor in [0, 1).
        eps: Positive numerical stability constant.

    Returns:
        A tuple (new_param, new_square_avg, new_acc_delta).

    Raises:
        ValueError: If input shapes do not match, lr is not positive,
            rho is outside [0, 1), or eps is not positive.
    """
    if not (param.shape == grad.shape == square_avg.shape == acc_delta.shape) or lr <= 0 or not 0 <= rho < 1 or eps <= 0:
        raise ValueError()

    new_square_avg = rho * square_avg + (1 - rho) * (grad**2)
    delta = (np.sqrt(acc_delta + eps) / np.sqrt(new_square_avg + eps)) * grad
    new_param = param - lr * delta
    new_acc_delta = rho * acc_delta + (1 - rho) * (delta ** 2)
    return new_param, new_square_avg, new_acc_delta
