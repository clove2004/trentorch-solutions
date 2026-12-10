import numpy as np


def l1_loss(input: np.ndarray, target: np.ndarray, reduction: str = "mean") -> float | np.ndarray:
    """
    input, target: same shape, any shape.
    reduction: "mean" (default), "sum", or "none".

    Mirrors torch.nn.functional.l1_loss: mean absolute error, not
    squared error. See Theory for why this changes MSE Loss's
    behavior around outliers.
    """
    abs_it = np.abs((input - target))
    if reduction == "mean":
        return float(np.mean(abs_it))
    elif reduction == "sum":
        return float(np.sum(abs_it))
    elif reduction == "none":
        return abs_it
    else:
        raise ValueError()
