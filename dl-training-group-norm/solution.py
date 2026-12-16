import numpy as np


def group_norm(x, num_groups, gamma, beta, eps=1e-5):
    """Apply group normalization.

    Args:
        x: Input array, shape (N, C, H, W) or (N, C).
        num_groups: Number of groups (must divide C).
        gamma: Scale parameter, shape (C,).
        beta: Shift parameter, shape (C,).
        eps: Numerical stability constant.

    Returns:
        Normalized output, same shape as x.

    Raises:
        ValueError: If C % num_groups != 0 or shapes don't match.
    """
    x = np.array(x, copy=True)
    num_groups = np.asarray(num_groups)
    gamma = np.asarray(gamma)
    beta = np.asarray(beta)
    N, C = x.shape[0], x.shape[1]

    if x.ndim not in (2, 4) or num_groups <= 0 or C % num_groups != 0 or gamma.shape != (C,) or beta.shape != (C,):
        raise ValueError()
    step = C // num_groups
    for i in range (N):
        for start in range (0, C, step):
            end = start + step
            mean = np.mean(x[i, start : end])
            var = np.var(x[i, start : end])
            shape = (step,) + (1,) * (x.ndim - 2)
            g = gamma[start:end].reshape(shape)
            b = beta[start:end].reshape(shape)
            x[i, start : end] = g*(x[i, start : end] - mean)/np.sqrt(var + eps) + b
    return x
