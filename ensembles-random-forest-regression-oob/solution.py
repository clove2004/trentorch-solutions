import numpy as np


def bootstrap_sample_with_oob(
    input: np.ndarray, targets: np.ndarray, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Like 02-bagging's bootstrap_sample, plus also returns which row
    indices were never drawn (the "out-of-bag" samples for this
    particular bootstrap draw).

    Returns:
        boot_input, boot_targets: the resampled data, same as before.
        oob_indices: sorted array of indices into the ORIGINAL input
        that never appeared in this bootstrap draw.
    """
    # TODO: Draw the resampled indices the same way bootstrap_sample
    # does. Then figure out which of the original 0..n_samples-1
    # indices never appeared in that draw (np.where on a boolean
    # "was this index drawn" array works well here).
    n_samples = input.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_samples, size=n_samples)
    was_drawn = np.zeros(n_samples, dtype=bool)
    was_drawn[indices] = True
    
    oob_indices = np.where(~was_drawn)[0]
    return input[indices], targets[indices], oob_indices


def train_random_forest_regressor(
    input: np.ndarray,
    targets: np.ndarray,
    n_trees: int,
    max_depth: int,
    seed: int | None = None,
) -> list[tuple[dict, np.ndarray]]:
    """
    Returns a list of (tree, oob_indices) pairs, one per tree, each
    tree trained via build_regression_tree on its own bootstrap sample.
    """
    # TODO: One rng, built once, before the loop. For each of n_trees:
    # bootstrap_sample_with_oob(), build_regression_tree() on the
    # resampled data, collect (tree, oob_indices).
    rng = np.random.default_rng(seed)
    n_samples = input.shape[0]
    forest = []
    for _ in range (n_trees):
        indices = rng.integers(0, n_samples, size=n_samples)
        was_drawn = np.zeros(n_samples, dtype=bool)
        was_drawn[indices] = True
        oob_indices = np.where(~was_drawn)[0]
        forest.append((build_regression_tree(input[indices], targets[indices], max_depth), oob_indices))
    return forest


def predict_random_forest_regressor(
    forest: list[tuple[dict, np.ndarray]], input: np.ndarray
) -> np.ndarray:
    """Averages every tree's prediction (regression: mean, not a vote)."""
    # TODO: predict_regression_tree() with every tree in the forest,
    # then average across trees for each sample.
    tree_prediction = []
    for tree, oob in forest:
        tree_prediction.append(predict_regression_tree(tree, input))
    tree_prediction = np.asarray(tree_prediction)
    forest_prediction = np.mean(tree_prediction, axis=0)
    return forest_prediction
    

def oob_error(forest: list[tuple[dict, np.ndarray]], input: np.ndarray, targets: np.ndarray) -> float:
    """
    For each training sample, averages predictions from only the trees
    that never saw it during training (its out-of-bag trees), then
    returns the mean squared error of those OOB predictions against
    targets. A sample that was in-bag for every tree contributes
    nothing (there's no OOB prediction to make for it).
    """
    # TODO: For each (tree, oob_indices) pair, add that tree's
    # predictions on input[oob_indices] into a running per-sample sum,
    # and increment a per-sample count. Average sum/count for samples
    # with count > 0, then compute MSE against targets for those samples.
    n_samples = input.shape[0]
    oob_counts = np.zeros(n_samples)
    tree_pred = np.zeros(n_samples)
    for i in range (n_samples):
        for tree, oob in forest:
            if i in oob:
                oob_counts[i] += 1
                tree_pred[i] += predict_regression_tree(tree, input[i:i+1])[0]
    valid_mask = oob_counts > 0
    if not np.any(valid_mask):
        return 0.0

    oob_pred = tree_pred[valid_mask] / oob_counts[valid_mask]
    return float(np.mean(
        (oob_pred - targets[valid_mask]) ** 2
    ))
