import numpy as np


def graphsage_layer(features, adj, weight, num_samples):
    """Apply GraphSAGE layer with neighbor sampling.

    Args:
        features: Node features, shape (num_nodes, input_dim).
        adj: Adjacency matrix, shape (num_nodes, num_nodes).
        weight: Weight matrix, shape (input_dim, output_dim).
        num_samples: Number of neighbors to sample per node.

    Returns:
        Updated features, shape (num_nodes, output_dim).
    """
    num_nodes, input_dim= features.shape
    _, output_dim = weight.shape
    d = np.sum(adj, axis=1)
    update_features = np.zeros((num_nodes, output_dim))
    for i in range (num_nodes):
        sum_h = np.zeros(input_dim)
        neighbors = np.where(adj[:, i] != 0)[0]
        if len(neighbors) == 0:
            continue 
        if len(neighbors) > num_samples:
            neighbors = np.random.choice(neighbors, num_samples, replace=False)
        for j in neighbors:
            if adj[j][i] != 0 and d[i] > 0 and d[j] > 0:
                sum_h += (adj[j][i] * features[j]/ np.sqrt(d[i] * d[j]))
        output = sum_h @ weight
        update_features[i] = output
    return update_features
