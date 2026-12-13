import numpy as np


def build_isolation_tree(input: np.ndarray, max_depth: int, rng: np.random.Generator) -> dict:
    """
    Builds one isolation tree: at each node, pick a random feature and a
    random threshold uniformly between that feature's min and max among
    the samples reaching this node, then split on it. No label, no
    impurity criterion, purely random.

    Returns a tree as nested dicts:
      leaf node:  {"leaf": True, "size": <number of samples at this leaf>}
      split node: {"leaf": False, "feature": i, "threshold": t, "left": ..., "right": ...}
    """
    # TODO: Base case -> leaf, if max_depth == 0, or 1 or fewer samples
    # remain, or the chosen feature is constant (min == max, no way to split).
    # Otherwise: rng.integers(0, n_features) for the feature,
    # rng.uniform(min, max) for the threshold, split on
    # column < threshold, recurse on each side with max_depth - 1.
    if max_depth == 0 or len(input) <= 1:
        return {"leaf": True, "size": len(input)}
    n_samples, n_features = input.shape
    feature = rng.integers(0, n_features)
    lo = input[:, feature].min()
    hi = input[:, feature].max()
    if lo == hi:
        return {"leaf": True, "size": len(input)}
    threshold = rng.uniform(lo, hi)
    left_input = input[input[:, feature] <= threshold]
    right_input = input[input[:, feature] > threshold]
    return {
        "leaf": False, "feature": feature, "threshold": threshold,
        "left": build_isolation_tree(left_input, max_depth - 1, rng),
        "right": build_isolation_tree(right_input, max_depth - 1, rng)
    }
    
def c(n):
    if n <= 1:
        return 0.0
    return 2*(np.log(n - 1) + 0.5772156649) - 2*(n - 1)/n
    
def path_length(tree: dict, x: np.ndarray, current_depth: int = 0) -> float:
    """
    Returns:
        the number of splits needed to isolate x, plus a correction
        term for the leaf's remaining, un-split sample count:
        2*(ln(n-1) + 0.5772156649) - 2*(n-1)/n for a leaf with n
        samples (0 if n <= 1), the average path length an unsuccessful
        binary search tree lookup would take over n items.
    """
    # TODO: If tree is a leaf, return current_depth + that correction
    # term. Otherwise, recurse left or right based on
    # x[tree["feature"]] < tree["threshold"], incrementing current_depth.
    if tree["leaf"] == True:
        n = tree["size"]
        return c(n) + current_depth
    else:
        if x[tree["feature"]] <= tree["threshold"]:
            return path_length(tree["left"], x, current_depth + 1)
        else:
            return path_length(tree["right"], x, current_depth + 1)


def isolation_forest_fit(
    input: np.ndarray, n_trees: int, max_depth: int, seed: int | None = None
) -> list[dict]:
    """Builds n_trees independent isolation trees, each on the FULL input (no bootstrapping)."""
    # TODO: One rng, built once. Build n_trees trees with it.
    rng = np.random.default_rng(seed)
    forest = []
    for _ in range (n_trees):
        forest.append(build_isolation_tree(input, max_depth, rng))
    return forest

def anomaly_scores(forest: list[dict], input: np.ndarray, sample_size: int) -> np.ndarray:
    """
    Returns:
        shape (n_samples,): anomaly score in (0, 1] for every row of
        input, 2^(-average_path_length / c(sample_size)), c(sample_size)
        being the same correction term path_length uses, evaluated at
        sample_size. Higher score means more anomalous (shorter average
        path to isolate).
    """
    # TODO: For each row of input, average its path_length() across
    # every tree in the forest, then plug into the formula above.
    scores = []
    n = len(input)
    c_n = c(n)
    for i in range (len(input)):
        path_lengths = []
        for tree in forest:
            path_lengths.append(path_length(tree, input[i], 0))
        path_lengths = np.asarray(path_lengths)
        avg_path = np.mean(path_lengths)
        score = 2**(-avg_path/c_n)
        scores.append(score)
    return np.asarray(scores)
