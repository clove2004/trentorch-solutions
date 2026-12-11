import numpy as np


def build_tree_pre_pruned(
    input: np.ndarray,
    labels: np.ndarray,
    max_depth: int,
    min_samples_leaf: int = 1,
) -> dict:
    """
    Like 03-best-split-minimal-tree's build_tree, with one more stopping
    rule: don't take a split if either resulting child would end up
    with fewer than min_samples_leaf samples.

    Every returned node (leaf or split) also carries a "default" field:
    the majority class of the training labels that reached this node,
    used later by prune_tree() as a fallback when no validation sample
    reaches a given node.
    """
    # TODO: Compute this node's majority class as `default`.
    # Stop conditions for a leaf (same as before, plus the new one):
    #   max_depth == 0, fewer than 2 samples, the node is already pure,
    #   find_best_split() finds nothing, OR the best split would leave
    #   a child with fewer than min_samples_leaf samples.
    # Otherwise recurse on both children with max_depth - 1.
    unique_vals, counts = np.unique(labels, return_counts=True)
    default_class = int(unique_vals[np.argmax(counts)])
    if max_depth == 0 or len(unique_vals) < 2 or len(labels) < 2 * min_samples_leaf:
        return {"leaf": True, "prediction": default_class, "default": default_class}
        
    best_fea, best_t, best_gain = find_best_split(input, labels)

    if best_fea is None:
        return {"leaf": True, "prediction": default_class, "default": default_class}
    
    left_mask = input[:, best_fea] <= best_t
    right_mask = ~left_mask
    
    if np.sum(left_mask) < min_samples_leaf or np.sum(right_mask) < min_samples_leaf:
        return {"leaf": True, "prediction": default_class, "default": default_class}
    
    left_labels = labels[left_mask]
    right_labels = labels[right_mask]
    
    left_input = input[left_mask]
    right_input = input[right_mask]
    return {
        "leaf": False,
        "feature": best_fea,
        "threshold": best_t,
        "default": default_class,
        "left": build_tree_pre_pruned(left_input, left_labels, max_depth - 1, min_samples_leaf),
        "right": build_tree_pre_pruned(right_input, right_labels, max_depth - 1, min_samples_leaf),
    }
    
def prune_tree(tree: dict, input_val: np.ndarray, labels_val: np.ndarray) -> dict:
    """
    Reduced-error post-pruning: given an already-built tree and a held-
    out validation set, walk the tree bottom-up. At each internal node,
    compare the validation error the subtree actually makes against the
    validation error a single leaf (predicting the majority class among
    the validation samples that reach this node) would make. Replace
    the subtree with that leaf whenever it does not increase error.

    Returns a new tree; the input tree is not mutated.
    """
    # TODO: If tree is a leaf, return it unchanged.
    # Otherwise: route input_val/labels_val to left/right by
    # tree["feature"]/tree["threshold"], recursively prune each side
    # first (bottom-up), then compare:
    #   - the recursively-pruned subtree's validation error
    #   - a single leaf's error, predicting the majority class of
    #     labels_val reaching this node (fall back to tree["default"]
    #     if no validation samples reach it)
    # Return the leaf if its error is <= the subtree's, else the
    # (already partially pruned) subtree.
    default_class = tree["default"]
    if tree["leaf"] == True:
        return {"leaf": True, "prediction": tree["prediction"], "default": default_class}

    fea = tree["feature"]
    threshold = tree["threshold"]
    if len(labels_val) > 0:
        left_mask = input_val[:, fea] <= threshold
        right_mask = ~left_mask
        left_val_input, left_val_labels = input_val[left_mask], labels_val[left_mask]
        right_val_input, right_val_labels = input_val[right_mask], labels_val[right_mask]
    else:
        empty_input = np.empty((0, input_val.shape[1]), dtype=input_val.dtype)
        empty_labels = np.empty((0,), dtype=labels_val.dtype)
        left_val_input, left_val_labels = empty_input, empty_labels
        right_val_input, right_val_labels = empty_input, empty_labels
        
    pruned_left = prune_tree(tree["left"], left_val_input, left_val_labels)
    pruned_right = prune_tree(tree["right"], right_val_input, right_val_labels)

    candidate = {
        "leaf": False,
        "feature": fea,
        "threshold": threshold,
        "default": default_class,
        "left": pruned_left,
        "right": pruned_right
    }
    if len(labels_val) == 0:
        return {"leaf": True, "prediction": default_class, "default": default_class}
    preds = predict_tree(candidate, input_val)
    subtree_error = np.sum(preds != labels_val)

    unique_vals, counts = np.unique(labels_val, return_counts=True)
    leaf_prediction = int(unique_vals[np.argmax(counts)])
    leaf_error = np.sum(labels_val != leaf_prediction)
    if leaf_error <= subtree_error:
        return {"leaf": True, "prediction": leaf_prediction, "default": default_class}
    return candidate
