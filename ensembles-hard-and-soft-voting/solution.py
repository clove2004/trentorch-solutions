import numpy as np


def hard_vote(predictions: np.ndarray) -> np.ndarray:
    """
    predictions: (n_models, n_samples) integer class labels.

    Returns:
        (n_samples,) majority label per sample; ties go to the smallest label.
    """
    # TODO: Majority vote per column.
    n_samples = predictions.shape[1]
    ans = np.zeros((n_samples,), dtype=predictions.dtype)
    for i in range (n_samples):
        pred_samp = predictions[:, i]
        unique_vals, counts = np.unique(pred_samp, return_counts=True)
        ans[i] = unique_vals[np.argmax(counts)]
    return ans

def soft_vote(probabilities: np.ndarray, weights=None) -> np.ndarray:
    """
    probabilities: (n_models, n_samples, n_classes).
    weights: optional (n_models,) non-negative weights.

    Returns:
        (n_samples,) class index with the highest (weighted) mean probability.
    """
    # TODO: Average across models, then argmax over classes.
    probs = np.asarray(probabilities, dtype=np.float64)
    n_models = probs.shape[0]

    if weights is None:
        w = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)

    weighted_probs = probs * w[:, None, None]
    avg_probs = np.sum(weighted_probs, axis=0)
    return np.argmax(avg_probs, axis=1)
