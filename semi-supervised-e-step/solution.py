import numpy as np


def responsibilities(X: np.ndarray, means: np.ndarray, covs: np.ndarray, priors: np.ndarray) -> np.ndarray:
    """
    Gaussian mixture responsibilities, shape (N, K), computed in log space.
    Raise ValueError for bad shapes, non-SPD covariances, or invalid priors.
    """
    X = np.asarray(X, dtype=float)
    means = np.asarray(means, dtype=float)
    covs = np.asarray(covs, dtype=float)
    priors = np.asarray(priors, dtype=float)
    if X.ndim != 2 or means.ndim != 2 or means.shape[1] != X.shape[1] or covs.shape != (means.shape[0], means.shape[1], means.shape[1]) or priors.shape != (means.shape[0],):
        raise ValueError()
    if (not np.all(np.isfinite(priors)) or np.any(priors <= 0)or not np.isclose(np.sum(priors), 1.0)):
        raise ValueError()
    def gaussian_log_likelihood_full_cov(x, mean, cov):
        D = x.shape[0]
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            raise ValueError()
        inv_cov = np.linalg.inv(cov)
        diff = x - mean
        quad = diff @ inv_cov @ diff
        return -0.5 * (D * np.log(2.0 * np.pi) + logdet + quad)
    n_samples, n_features = X.shape
    k = priors.shape[0]
    log_resp = np.zeros((n_samples, k))
    for i in range (n_samples):
        for j in range (k):
            log_resp[i][j] = np.log(priors[j]) + gaussian_log_likelihood_full_cov(X[i], means[j], covs[j])
    max_log = np.max(log_resp, axis=1, keepdims=True)
    exp_resp = np.exp(log_resp - max_log)
    gamma = exp_resp / np.sum(exp_resp, axis=1, keepdims=True)
    
    return gamma


def semi_supervised_e_step(
    X: np.ndarray,
    y: np.ndarray,
    means: np.ndarray,
    covs: np.ndarray,
    priors: np.ndarray,
) -> np.ndarray:
    """
    Responsibilities with labeled rows (y >= 0) replaced by one-hot vectors.
    y uses -1 for unlabeled points.
    """
    y = np.asarray(y)
    X = np.asarray(X)
    means = np.asarray(means, dtype=float)
    covs = np.asarray(covs, dtype=float)
    priors = np.asarray(priors, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError()
    N = X.shape[0]
    K = np.asarray(means).shape[0]
    if np.any((y < -1) | (y >= K)):
        raise ValueError()
    resp = responsibilities(X, means, covs, priors)
    for i in range (N):
        if y[i] == -1:
            continue 
        resp[i] = np.zeros(K, dtype=float)
        resp[i][y[i]] = 1.0
    return resp
