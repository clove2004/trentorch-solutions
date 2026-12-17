import numpy as np


def detect_over_smoothing(features, adj, num_layers):
    """Detect over-smoothing by measuring feature divergence.

    Args:
        features: Node features, shape (num_nodes, feature_dim).
        adj: Adjacency matrix, shape (num_nodes, num_nodes).
        num_layers: Number of GNN layers to simulate.

    Returns:
        Divergence scores per layer, shape (num_layers,).
    """
    num_nodes, feature_dim= features.shape
    d = np.sum(adj, axis=1)
    d_inv_sqrt = np.zeros_like(d, dtype=float)
    mask = d > 0
    d_inv_sqrt[mask] = 1.0 / np.sqrt(d[mask])
    D_inv_sqrt = np.diag(d_inv_sqrt)
    A_hat = D_inv_sqrt @ adj @ D_inv_sqrt
    divergences = []
    for _ in range (num_layers):
        features = A_hat @ features
        var_features = np.var(features, axis=0)
        divergences.append(np.mean(var_features))
    return np.asarray(divergences)
