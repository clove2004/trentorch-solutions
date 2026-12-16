import numpy as np

def mdn_loss(y, pi, mu, sigma):
    """Compute Mixture Density Network loss.

    Args:
        y: Target values (shape N,).
        pi: Mixture weights (shape N, K), sum to 1 per sample.
        mu: Gaussian means (shape N, K).
        sigma: Gaussian standard deviations (shape N, K), all > 0.

    Returns:
        Scalar loss value.

    Raises:
        ValueError: If shapes don't match or sigma <= 0.
    """
    if np.any(sigma <= 0) or pi.shape != mu.shape or mu.shape != sigma.shape:
        raise ValueError()
    N, K = sigma.shape
    y = np.atleast_1d(np.asarray(y))
    if y.shape != (N,):
        raise ValueError()
    y_col = y[:, np.newaxis]
    log_gauss = (-0.5 * np.log(2.0 * np.pi)- np.log(sigma)- 0.5 * ((y_col - mu) / sigma) ** 2)
    safe_log_pi = np.where(pi > 0, np.log(pi), -np.inf)
    log_weighted = safe_log_pi + log_gauss
    weighted = np.exp(log_weighted)
    loss = np.zeros(N)
    for i in range (N):
        loss[i] = -np.log(np.sum(weighted[i]))
    return np.mean(loss)
