import numpy as np


def gat_attention_weights(features, adj):
    """Compute attention weights for GAT.

    Args:
        features: Node features, shape (num_nodes, feature_dim).
        adj: Adjacency matrix, shape (num_nodes, num_nodes).

    Returns:
        Attention weights, shape (num_nodes, num_nodes).
    """
    features = np.asarray(features, dtype=np.float64)
    adj = np.asarray(adj)
    mask = adj > 0

    scores = features @ features.T
    masked_scores = np.where(mask, scores, -np.inf)

    row_max = np.max(masked_scores, axis=1, keepdims=True)
    safe_row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    exp_scores = np.where(mask, np.exp(masked_scores - safe_row_max), 0.0)
    row_sum = np.sum(exp_scores, axis=1, keepdims=True)
    safe_row_sum = np.where(row_sum > 0, row_sum, 1.0)
    return np.where(row_sum > 0, exp_scores / safe_row_sum, 0.0)
