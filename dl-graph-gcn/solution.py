import numpy as np


def gcn_layer(features, adj, weight):
    """Apply one GCN layer.

    Args:
        features: Node features, shape (num_nodes, input_dim).
        adj: Adjacency matrix, shape (num_nodes, num_nodes).
        weight: Weight matrix, shape (input_dim, output_dim).

    Returns:
        Updated features, shape (num_nodes, output_dim).
    """
    num_nodes, input_dim= features.shape
    _, output_dim = weight.shape
    d = np.sum(adj, axis=1)
    update_features = np.zeros((num_nodes, output_dim))
    for i in range (num_nodes):
        sum_h = np.zeros(input_dim)
        for j in range (num_nodes):
            if adj[i][j] != 0 and d[i] > 0 and d[j] > 0:
                sum_h += (adj[i][j] * features[j]/ np.sqrt(d[i] * d[j]))
        output = sum_h @ weight
        update_features[i] = output
    return update_features
