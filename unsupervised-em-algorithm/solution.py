import numpy as np


def gmm_log_likelihood(
    input: np.ndarray, weights: np.ndarray, means: np.ndarray, variances: np.ndarray
) -> float:
    """
    Returns:
        the total log-likelihood of input under the current mixture:
        sum over samples of log( sum over components of
        weight[j] * P(x_i | component j) ).
    """
    # TODO: Same log_probs[i,j] = log(weights[j]) + gaussian_log_likelihood(...)
    # matrix as gmm_e_step. This time, instead of normalizing each row
    # into responsibilities, sum each row in a numerically stable way
    # (log-sum-exp: subtract the row max, exponentiate, sum, take log,
    # add the max back), then sum those per-sample values across all
    # samples.
    input = np.asarray(input)
    weights = np.asarray(weights)
    means = np.asarray(means)
    variances = np.asarray(variances)
    n_samples = input.shape[0]
    k = len(weights)
    
    log_probs = np.zeros((n_samples, k))

    for i in range(n_samples):
        for j in range(k):
            log_probs[i, j] = np.log(weights[j])+ gaussian_log_likelihood(input[i], means[j], variances[j])
        
    max_log = np.max(log_probs, axis=1, keepdims=True) # shape (n_samples, 1)
    sum_exp = np.sum(np.exp(log_probs - max_log), axis=1) # shape (n_samples,)
    per_sample = max_log.squeeze() + np.log(sum_exp)      # shape (n_samples,)
    
    return float(np.sum(per_sample))


def fit_gmm(input: np.ndarray, n_components: int, max_iter: int, seed: int | None = None) -> dict:
    """
    Assembles 04-gaussian-mixture's gmm_e_step/gmm_m_step into the full
    EM training loop.

    Returns a dict: {"weights", "means", "variances", "responsibilities"
    (from the LAST E-step), "log_likelihood_history" (array, one entry
    per iteration, after that iteration's M-step)}.
    """
    # TODO: Initialize: pick n_components distinct random rows of input
    # (rng.choice without replacement) as the initial means, uniform
    # weights (1/n_components each), variances = the overall per-feature
    # variance of input, tiled for every component.
    # Repeat max_iter times: E-step, M-step, then record
    # gmm_log_likelihood() of the just-updated parameters.
    input = np.asarray(input)
    n_samples, n_features = input.shape
    k = n_components
    np.random.seed(seed)
    indices = np.random.choice(n_samples, k, replace=False)
    means = input[indices]
    weights = np.ones(k) / k
    var_init = np.var(input, axis=0)
    variances = np.tile(var_init, (k, 1))
    log_likelihood_history = []
    resp = None
    for _ in range (max_iter):
        resp = gmm_e_step(input, weights, means, variances)
        weights, means, variances = gmm_m_step(input, resp)
        log_likelihood_history.append(gmm_log_likelihood(input, weights, means, variances))
    return {
        "means": means,
        "weights": weights,
        "variances": variances,
        "responsibilities": resp,
        "log_likelihood_history": np.array(log_likelihood_history)
    }
