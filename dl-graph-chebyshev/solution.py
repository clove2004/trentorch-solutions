import numpy as np


def chebyshev_conv(features, adj, weight, k=3):
    """Apply Chebyshev graph convolution.

    Args:
        features: Node features, shape (num_nodes, input_dim).
        adj: Adjacency matrix, shape (num_nodes, num_nodes).
        weight: Weight matrix, shape (k+1, input_dim, output_dim).
        k: Order of Chebyshev polynomial.

    Returns:
        Updated features, shape (num_nodes, output_dim).
    """
    num_nodes, input_dim= features.shape
    _,_, output_dim = weight.shape
    d = np.sum(adj, axis=1)
    d_inv_sqrt = np.zeros_like(d, dtype=float)
    mask = d > 0
    d_inv_sqrt[mask] = 1.0 / np.sqrt(d[mask])
    D_inv_sqrt = np.diag(d_inv_sqrt)
    L = np.eye(num_nodes) - D_inv_sqrt @ adj @ D_inv_sqrt
    L_hat = L - np.eye(num_nodes)
    P0 = features
    P1 = L_hat @ features
    P_k = None
    output = np.zeros((num_nodes, output_dim))
    if k == 0:
        P_k = P0
        output += P0 @ weight[0]
    elif k == 1:
        P_k = P1
        output += P0 @ weight[0]
        output += P1 @ weight[1]
    else:
        output += P0 @ weight[0]
        output += P1 @ weight[1]
        for _ in range (2, k + 1):
            P_k = 2*L_hat @ P1 - P0
            P0 = P1
            P1 = P_k
            output += P_k @ weight[k]
    return output
