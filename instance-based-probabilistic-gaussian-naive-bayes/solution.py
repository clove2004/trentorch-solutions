import numpy as np


def gaussian_nb_fit(input: np.ndarray, labels: np.ndarray, var_smoothing: float = 1e-9) -> dict:
    """
    input: shape (n_samples, n_features), real-valued this time (not
    binary, that was 02-naive-bayes-bernoulli).

    Returns a dict: {"classes": ..., "log_priors": {class: log P(class)},
    "means": {class: array (n_features,)}, "variances": {class: array (n_features,)}}.

    var_smoothing: a small fraction of the largest feature variance
    across the WHOLE dataset, added to every class's per-feature
    variance, so a feature that's exactly constant within some class
    never gets a variance of literal 0.
    """
    # TODO: epsilon = var_smoothing * np.var(input, axis=0).max()
    # For each distinct class c:
    #   log_priors[c] = log(count of class c / n_samples)
    #   means[c] = mean of that class's rows, per feature
    #   variances[c] = variance of that class's rows, per feature, + epsilon
    epsilon = var_smoothing * np.var(input, axis=0).max()
    unique_vals, counts = np.unique(labels, return_counts=True)
    probs = counts / len(labels)
    log_priors = dict()
    for i in range (len(unique_vals)):
        log_priors[unique_vals[i]] = np.log(probs[i])
    classes = unique_vals
    means, variances = dict(), dict()
    n_features = input.shape[1]
    for c in classes:
        input_c = input[labels == c]
        means[c] = np.mean(input_c, axis=0)
        variances[c] = np.var(input_c, axis=0) + epsilon
    return {"classes": classes,
            "log_priors": log_priors,
            "means": means,
            "variances": variances}


def gaussian_log_likelihood(x: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> float:
    """
    x, mean, variance: shape (n_features,).

    Returns:
        log P(x | class), assuming every feature is an independent
        Gaussian given the class (Naive Bayes's independence
        assumption, applied to continuous features this time).
    """
    # TODO: sum over features of the Gaussian log-density:
    # -0.5*log(2*pi*variance) - (x-mean)^2 / (2*variance)
    return np.sum(-0.5*np.log(2*np.pi*variance) - ((x-mean)**2)/(2*variance))


def gaussian_nb_predict(model: dict, queries: np.ndarray) -> np.ndarray:
    """Same scoring/argmax pattern as 02-naive-bayes-bernoulli's bernoulli_nb_predict."""
    # TODO: For each query, score every class by log_prior +
    # gaussian_log_likelihood(query, means[c], variances[c]), pick the
    # class with the highest score.
    n_queries = queries.shape[0]
    ans = np.zeros((n_queries,), dtype=model["classes"].dtype)
    for i in range (n_queries):
        best_c, best_score = None, -np.inf
        for c in model["classes"]:
            score = gaussian_log_likelihood(queries[i], model["means"][c], model["variances"][c]) + model["log_priors"][c]
            if score > best_score:
                best_c = c
                best_score = score
        ans[i] = best_c
    return ans
