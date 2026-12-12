import numpy as np


def build_histogram(values: np.ndarray, n_bins: int) -> np.ndarray:
    """
    Returns n_bins + 1 evenly-spaced bin edges covering
    [values.min(), values.max()], the same shape np.linspace produces.
    """
    # TODO: one line, np.linspace over the min/max of values.
    return np.linspace(values.min(), values.max(), n_bins + 1)


def find_best_split_histogram(
    input: np.ndarray, labels: np.ndarray, n_bins: int
) -> tuple[int, float, float] | None:
    """
    Like 03-best-split-minimal-tree's find_best_split, except candidate
    thresholds come from a fixed number of histogram bin boundaries per
    feature (build_histogram), not every unique value in the data.
    """
    # TODO: For each feature, build_histogram() it into n_bins bins,
    # then try only the INTERIOR bin edges (skip the first and last,
    # they'd put every sample on one side) as candidate thresholds,
    # scored with information_gain() same as find_best_split.
    n_samples, n_features = input.shape
    best_fea, best_t, best_gain = None, None, -np.inf
    for fea in range (n_features):
        unique_val = np.unique(input[:, fea])
        thresholds = build_histogram(unique_val, n_bins)
        for t in thresholds[1:-1]:
            left_labels = labels[input[:, fea] <= t]
            right_labels = labels[input[:, fea] > t]
            gain = information_gain(labels, left_labels, right_labels)
            if gain > 0 and gain > best_gain:
                best_gain = gain
                best_fea = fea
                best_t = t
    if best_fea is None:
        return None
    return best_fea, best_t, best_gain
