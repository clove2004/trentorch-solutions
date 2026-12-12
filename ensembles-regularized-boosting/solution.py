import numpy as np


def xgboost_leaf_value(gradients: np.ndarray, hessians: np.ndarray, lam: float) -> float:
    """The L2-regularized optimal constant value for a leaf: -sum(g) / (sum(h) + lam)."""
    # TODO: one line, straight from the formula above.
    if (np.sum(hessians) + lam) == 0.0:
        return 0.0
    return -np.sum(gradients) / (np.sum(hessians) + lam)


def xgboost_split_gain(
    gradients: np.ndarray, hessians: np.ndarray, left_mask: np.ndarray, lam: float
) -> float:
    """
    The regularized gain of a candidate split:
      0.5 * [ G_left^2/(H_left+lam) + G_right^2/(H_right+lam) - G^2/(H+lam) ]
    where G/H are the parent's total gradient/hessian sums.
    """
    # TODO: Sum gradients/hessians for the parent, the left side
    # (left_mask), and the right side (~left_mask), then plug into the
    # formula above.
    grad_left, hes_left =  gradients[left_mask], hessians[left_mask]
    grad_right, hes_right =  gradients[~left_mask], hessians[~left_mask]
    G = np.sum(gradients)
    H = np.sum(hessians)
    G_left = np.sum(gradients[left_mask])
    H_left = np.sum(hessians[left_mask])
    G_right = np.sum(gradients[~left_mask])
    H_right = np.sum(hessians[~left_mask])
    
    if (H_left+lam) == 0.0 or (H_right+lam) == 0.0 or (H+lam) == 0.0:
        return 0.0
    return 0.5 * ((G_left**2)/(H_left+lam) + (G_right**2)/(H_right+lam) - (G**2)/(H+lam))

def find_best_regularized_split(
    input: np.ndarray, gradients: np.ndarray, hessians: np.ndarray, lam: float
) -> tuple[int, float, float] | None:
    """Same search as find_best_regression_split, scored by xgboost_split_gain."""
    # TODO: For each feature, try every midpoint-between-consecutive-
    # unique-values threshold. Track the best (feature, threshold, gain).
    n_samples, n_features = input.shape
    best_fea, best_t, best_gain = None, None, -np.inf
    for fea in range (n_features):
        unique_val = np.unique(input[:, fea])
        for i in range (1, len(unique_val)):
            t = (unique_val[i] + unique_val[i - 1])/2
            left_mask = input[:, fea] <= t
            gain = xgboost_split_gain(gradients, hessians, left_mask, lam)
            if gain > 0 and gain > best_gain:
                best_gain = gain
                best_fea = fea
                best_t = t
    if best_fea is None:
        return None
    return best_fea, best_t, best_gain


def build_regularized_tree(
    input: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    max_depth: int,
    lam: float,
) -> dict:
    """
    Same recursive structure as build_regression_tree, with two
    differences: the split criterion is xgboost_split_gain (not
    variance reduction), and a leaf's value is xgboost_leaf_value, not
    a plain mean.
    """
    # TODO: Base case (max_depth==0 or fewer than 2 samples) -> leaf
    # with xgboost_leaf_value(). Otherwise find_best_regularized_split(),
    # recurse on each side with max_depth - 1, or leaf if no split found.
    if max_depth == 0 or len(input) < 2 or find_best_regularized_split(input, gradients, hessians, lam) is None:
        return {"leaf": True, "prediction": xgboost_leaf_value(gradients, hessians, lam)}
    fea, t, gain = find_best_regularized_split(input, gradients, hessians, lam)
    left_mask = input[:, fea] <= t
    return {"leaf": False, "feature": fea, "threshold": t,
            "left": build_regularized_tree(input[left_mask], gradients[left_mask], hessians[left_mask], max_depth - 1, lam), 
            "right": build_regularized_tree(input[~left_mask], gradients[~left_mask], hessians[~left_mask], max_depth - 1, lam)}


def train_regularized_boosting(
    input: np.ndarray,
    targets: np.ndarray,
    n_trees: int,
    max_depth: int,
    learning_rate: float,
    lam: float,
) -> tuple[float, list[dict]]:
    """
    Same accumulation loop as 04-full-boosting-loop's
    train_gradient_boosting, using build_regularized_tree instead of
    build_regression_tree. Hessians are constant (1.0 per sample) for
    squared-error loss; gradients are (prediction - target), the
    derivative of 0.5*(prediction-target)^2 with respect to prediction.
    """
    # TODO: initial_prediction = mean(targets), hessians = ones like
    # targets. Repeat n_trees times: gradients = predictions - targets,
    # build_regularized_tree() on (input, gradients, hessians, max_depth, lam),
    # predictions += learning_rate * predict_regression_tree(tree, input).
    initial_prediction = float(np.mean(targets))
    n_samples = input.shape[0]
    predictions = np.full(n_samples, initial_prediction, dtype=np.float64)
    trees = []
    hessians = np.ones_like(targets)
    for _ in range (n_trees):
        gradients = predictions - targets
        tree = build_regularized_tree(input, gradients, hessians, max_depth, lam)
        predictions += learning_rate * predict_regression_tree(tree, input)
        trees.append(tree)
    return initial_prediction, trees


def predict_regularized_boosting(
    initial_prediction: float,
    trees: list[dict],
    learning_rate: float,
    input: np.ndarray,
) -> np.ndarray:
    """Identical replay logic to 04-full-boosting-loop's predict_gradient_boosting."""
    # TODO: initial_prediction, plus learning_rate * each tree's
    # prediction, summed across every tree.
    n_samples = input.shape[0]
    predictions = np.full(n_samples, initial_prediction, dtype=np.float64)
    for tree in trees:
        predictions += learning_rate * predict_regression_tree(tree, input)
    return predictions
