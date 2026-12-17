import numpy as np


def message_passing(features, adj, message_fn):
    """Perform message passing on a graph.

    Args:
        features: Node features, shape (num_nodes, feature_dim).
        adj: Adjacency matrix, shape (num_nodes, num_nodes).
        message_fn: Callable taking (sender_features, receiver_features).

    Returns:
        Updated features, shape (num_nodes, feature_dim).
    """
    features = np.asarray(features, dtype=float)
    adj = np.asarray(adj)
    num_nodes, feature_dim = features.shape
    ans = np.zeros((num_nodes, feature_dim), dtype=float)
    for i in range (num_nodes):
        neighbors = np.where(adj[:, i] != 0)[0]
        for j in neighbors:
            ans[i] += message_fn(features[j], features[i])
        if len(neighbors) > 0:
            ans[i] /= len(neighbors)
    return ans
