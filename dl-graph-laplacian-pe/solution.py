import numpy as np


def laplacian_positional_encoding(adj, k=10):
    """Compute Laplacian positional encoding for nodes.

    Args:
        adj: Adjacency matrix, shape (num_nodes, num_nodes).
        k: Number of eigenvectors to keep.

    Returns:
        Positional encodings, shape (num_nodes, k).
    """
    num_nodes = len(adj)
    d = np.sum(adj, axis=1)
    d_inv_sqrt = np.zeros_like(d, dtype=float)
    mask = d > 0
    d_inv_sqrt[mask] = 1.0 / np.sqrt(d[mask])
    D_inv_sqrt = np.diag(d_inv_sqrt)
    L = np.eye(num_nodes) - D_inv_sqrt @ adj @ D_inv_sqrt
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    pe = eigenvectors[:, :k]
    if pe.shape[1] < k:
        padding = np.zeros((num_nodes, k - pe.shape[1]))
        pe = np.concatenate([pe, padding], axis=1)
    return pe
