import numpy as np


def instance_norm(x, gamma, beta, eps=1e-5):
    """Apply instance normalization.

    Args:
        x: Input array, shape (N, C, H, W) or (N, C).
        gamma: Scale parameter, shape (C,).
        beta: Shift parameter, shape (C,).
        eps: Numerical stability constant.

    Returns:
        Normalized output, same shape as x.

    Raises:
        ValueError: If gamma/beta shapes don't match C.
    """
    x = np.array(x, copy=True)
    gamma = np.asarray(gamma)
    beta = np.asarray(beta)
    N, C = x.shape[0], x.shape[1]

    if x.ndim not in (2, 4) or gamma.shape != (C,) or beta.shape != (C,):
        raise ValueError()
    for i in range (N):
        for j in range (C):
            mean = np.mean(x[i, j])
            var = np.var(x[i, j])
            x[i, j] = gamma[j]*(x[i, j] - mean)/np.sqrt(var + eps) + beta[j]
    return x
