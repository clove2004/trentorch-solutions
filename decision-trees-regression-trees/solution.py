import numpy as np


def variance(targets: np.ndarray) -> float:
    """Population variance of targets. Empty input has variance 0.0 by convention."""
    # TODO: np.var handles this in one call -- just guard the empty case.
    if len(targets) == 0:
        return 0.0
    mean = np.mean(targets)
    return np.mean((targets - mean)**2)


def variance_reduction(
    parent_targets: np.ndarray,
    left_targets: np.ndarray,
    right_targets: np.ndarray,
) -> float:
    """Same shape as information_gain, with variance in place of Gini impurity."""
    # TODO: parent variance minus the size-weighted average of the two
    # children's variances.
    n_left, n_right, n = len(left_targets), len(right_targets), len(parent_targets)
    if n == 0:
        return 0.0
    return variance(parent_targets) - (n_left/n)*variance(left_targets) - (n_right/n)*variance(right_targets)

def find_best_regression_split(
    input: np.ndarray, targets: np.ndarray
) -> tuple[int, float, float] | None:
    """Same search as find_best_split, scored by variance_reduction instead of information_gain."""
    # TODO: For each feature, try every midpoint-between-consecutive-
    # unique-values threshold. Track the best (feature, threshold,
    # reduction) seen.
    n_samples, n_features = input.shape
    best_fea, best_t, best_var_reduct = None, None, -np.inf
    for fea in range (n_features):
        unique_val = np.unique(input[:, fea])
        for i in range (1, len(unique_val)):
            t = (unique_val[i] + unique_val[i - 1])/2
            left_targets = targets[input[:, fea] <= t]
            right_targets = targets[input[:, fea] > t]
            var_reduct = variance_reduction(targets, left_targets, right_targets)
            if var_reduct > 0 and var_reduct > best_var_reduct:
                best_var_reduct = var_reduct
                best_fea = fea
                best_t = t
    if best_fea is None:
        return None
    return best_fea, best_t, best_var_reduct


def build_regression_tree(input: np.ndarray, targets: np.ndarray, max_depth: int) -> dict:
    """
    Same recursive structure as build_tree, for regression:
      leaf node:  {"leaf": True, "prediction": <mean of this node's targets>}
      split node: {"leaf": False, "feature": i, "threshold": t, "left": ..., "right": ...}

    Stop at a leaf when max_depth reaches 0, fewer than 2 samples
    remain, every target in this node is already identical (variance
    0), or find_best_regression_split finds nothing.
    """
    # TODO: Base case -> leaf with prediction = mean(targets).
    # Otherwise: find_best_regression_split(), then recurse on each
    # side with max_depth - 1.
    if max_depth == 0 or len(targets) < 2 or variance(targets) == 0:
        return {"leaf": True, "prediction": float(np.mean(targets))}
    fea, t, gain = find_best_regression_split(input, targets)
    left_targets = targets[input[:, fea] <= t]
    right_targets = targets[input[:, fea] > t]
    left_input = input[input[:, fea] <= t]
    right_input = input[input[:, fea] > t]
    return {"leaf": False, "feature": fea, "threshold": t,
            "left": build_regression_tree(left_input, left_targets, max_depth - 1), 
            "right": build_regression_tree(right_input, right_targets, max_depth - 1)}


def predict_regression_tree(tree: dict, input: np.ndarray) -> np.ndarray:
    """Same traversal as predict_tree, returning float predictions instead of class targets."""
    # TODO: For each row, walk from the root to a leaf the same way
    # predict_tree does, and record that leaf's prediction.
    n_samples, n_features = input.shape
    def pred_sample(tree_samp, x):
        if tree_samp["leaf"] == True:
            return tree_samp["prediction"]
        if x[tree_samp["feature"]] <= tree_samp["threshold"]:
            return pred_sample(tree_samp["left"], x)
        else:
            return pred_sample(tree_samp["right"], x)
    ans = []
    for i in range (n_samples):
        ans.append(pred_sample(tree, input[i]))
    ans = np.asarray(ans)
    return np.asarray(ans, dtype=float)
