import numpy as np


def local_response_norm(x, k=2.0, alpha=1e-4, beta=0.75, n=5):
    """Apply local response normalization.

    Args:
        x: Input array, shape (N, C, H, W).
        k: Constant bias.
        alpha: Scaling constant for neighborhood sum.
        beta: Exponent constant.
        n: Neighborhood size (number of channels to consider).

    Returns:
        Normalized output, same shape as x.

    Raises:
        ValueError: If parameters are invalid.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    if x.ndim != 4 or not np.isscalar(k) or not np.isfinite(k) or k <= 0 or not np.isscalar(alpha) or not np.isfinite(alpha) or alpha < 0 or not np.isscalar(beta) or not np.isfinite(beta) or beta < 0:
        raise ValueError()
    if n <= 0:
        raise ValueError()
    N, C, H, W = x.shape
    out = np.zeros_like(x)
    half = n // 2

    for c in range (C):
        start = max(0, c - half)
        end = min(C - 1, c + half)
        d = (k + alpha * np.sum(x[:, start:end, :, :]**2, axis=1)) ** (-beta)
        out[:, c, :, :] = x[:, c, :, :] * d
    return out
