import numpy as np


def gradient_noise_scale(per_example_grads: np.ndarray) -> float:
    """tr(covariance) / ||mean gradient||^2 from per-example gradients."""
    # TODO
    grads = np.asarray(per_example_grads, dtype=float)
    n = grads.shape[0] 
    diffs = grads - np.mean(grads,axis=0,keepdims=True)
    trace_sigma = np.sum(diffs ** 2) / (n - 1)
    g_mean_norm_sq = np.sum(np.mean(grads,axis=0,keepdims=True) ** 2)
    return float(trace_sigma / g_mean_norm_sq)


def steps_to_target(batch_size: float, s_min: float, b_crit: float) -> float:
    """S = s_min * (1 + b_crit / batch_size)."""
    # TODO
    return s_min * (1 + b_crit / batch_size)
