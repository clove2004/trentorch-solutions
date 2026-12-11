import numpy as np


def find_best_split(input: np.ndarray, labels: np.ndarray) -> tuple[int, float, float] | None:
    """
    input:  shape (n_samples, n_features)
    labels: shape (n_samples,)

    Searches every feature and every candidate threshold (the midpoint
    between each pair of consecutive sorted unique values of that
    feature) for the split "feature <= threshold vs. feature >
    threshold" that maximizes information_gain.

    Returns:
        (feature_index, threshold, gain) for the best split found, or
        None if no split improves on the parent's impurity at all.
    """
    # TODO: For each feature, try every midpoint-between-consecutive-
    # unique-values threshold (guaranteed to put at least one sample on
    # each side). Track the best (feature, threshold, gain) seen, using
    # information_gain() and the node's true labels on each side.
    n_samples, n_features = input.shape
    best_fea, best_t, best_gain = None, None, -np.inf
    for fea in range (n_features):
        unique_val = np.unique(input[:, fea])
        for i in range (1, len(unique_val)):
            t = (unique_val[i] + unique_val[i - 1])/2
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

def build_tree(input: np.ndarray, labels: np.ndarray, max_depth: int) -> dict:
    """
    Recursively builds a decision tree using find_best_split() at every
    node.

    Returns a tree as nested dicts:
      leaf node:  {"leaf": True, "prediction": <majority class, int>}
      split node: {"leaf": False, "feature": <int>, "threshold": <float>,
                   "left": <subtree>, "right": <subtree>}

    Stop and return a leaf when: max_depth reaches 0, fewer than 2
    samples remain, the node is already pure, or find_best_split()
    finds no split that improves on the parent at all.
    """
    # TODO: Base case -> leaf with the majority class.
    # Otherwise: find_best_split(), then recurse on each side with
    # max_depth - 1, and assemble the split node.
    unique_vals, counts = np.unique(labels, return_counts=True)
    if max_depth == 0 or len(unique_vals) < 2 or find_best_split(input, labels) is None:
        return {"leaf": True, "prediction": int(unique_vals[np.argmax(counts)])}
    fea, t, gain = find_best_split(input, labels)
    left_labels = labels[input[:, fea] <= t]
    right_labels = labels[input[:, fea] > t]
    left_input = input[input[:, fea] <= t]
    right_input = input[input[:, fea] > t]
    return {"leaf": False, "feature": fea, "threshold": t,
            "left": build_tree(left_input, left_labels, max_depth - 1), 
            "right": build_tree(right_input, right_labels, max_depth - 1)}


def predict_tree(tree: dict, input: np.ndarray) -> np.ndarray:
    """
    input: shape (n_samples, n_features)

    Returns:
        shape (n_samples,), the predicted class for each row, found by
        walking the tree from the root to a leaf.
    """
    # TODO: For each row, walk from the root: at a split node, go left
    # if input[i, feature] <= threshold, else right. Stop at a leaf and
    # record its prediction.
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
    return ans
