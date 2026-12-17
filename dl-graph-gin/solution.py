import numpy as np


def gin_layer(features, adj, weight, epsilon=0.0):
    """Apply GIN layer.

    Args:
        features: Node features, shape (num_nodes, input_dim).
        adj: Adjacency matrix, shape (num_nodes, num_nodes).
        weight: Weight matrix, shape (input_dim, output_dim).
        epsilon: Scalar parameter.

    Returns:
        Updated features, shape (num_nodes, output_dim).
    """
    num_nodes, input_dim = features.shape
    _, output_dim = weight.shape

    ans = np.zeros((num_nodes, output_dim))
    for i in range (num_nodes):
        neighbors = np.where(adj[:, i] != 0)[0]
        neighbors = neighbors[neighbors != i]
        c = np.sum(features[neighbors], axis=0) if len(neighbors) > 0 else np.zeros(input_dim)
        c = c + (1 + epsilon) * features[i]
        ans[i] = c @ weight
    return ans
