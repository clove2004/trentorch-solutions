import numpy as np


def random_forest_predict(trees: list[dict], input: np.ndarray) -> np.ndarray:
    """
    trees: a list of already-built trees (03-best-split-minimal-tree's
    build_tree output), each trained independently.
    input: shape (n_samples, n_features)

    Returns:
        shape (n_samples,), the majority-vote class across every tree's
        prediction for each sample. Ties broken by the lower class label.
    """
    # TODO: Run predict_tree() for every tree in trees, collect the
    # predictions into shape (n_trees, n_samples), then for each sample
    # (each column) take the class with the most votes across trees.
    pred = []
    for tree in trees:
        pred.append(predict_tree(tree, input))
    pred = np.asarray(pred)
    n_samples = pred.shape[1]
    ans = np.zeros((n_samples,))
    for i in range (n_samples):
        unique_val, counts = np.unique(pred[:, i], return_counts=True)
        ans[i] = unique_val[np.argmax(counts)]
    return ans
