import numpy as np


def spectral_clustering(W: np.ndarray, k: int) -> np.ndarray:
    """
    Cluster the nodes of a weighted undirected graph given by affinity
    matrix W. Uses the k smallest eigenvectors of the normalized Laplacian,
    row-normalized, then deterministic farthest-first k-means.
    Raises ValueError when W is not square and symmetric, or k is out of range.
    """
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError()
    if not np.allclose(W, W.T):
        raise ValueError()
    n = W.shape[0]
    if not 1 <= k <= n:
        raise ValueError()
        
    d = np.sum(W, axis=1)
    d_inv_sqrt = np.zeros_like(d)
    mask = d > 0
    d_inv_sqrt[mask] = 1.0 / np.sqrt(d[mask])
    D_inv_sqrt = np.diag(d_inv_sqrt)
    L = np.eye(n) - D_inv_sqrt @ W @ D_inv_sqrt
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    embedding = eigenvectors[:, :k] # (n, k)
    row_norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    row_norms[row_norms == 0] = 1.0
    embedding_norm = embedding / row_norms

    n = embedding_norm.shape[0]
    centers = [embedding_norm[0]] 
    
    for _ in range(1, k):
        centers_arr = np.array(centers) # (num_chosen, k)
        dists_sq = np.sum((embedding_norm[:, None, :] - centers_arr[None, :, :])**2, axis=2)
        min_dists_sq = np.min(dists_sq, axis=1) # shape (n,)
        farthest_idx = np.argmax(min_dists_sq)
        centers.append(embedding_norm[farthest_idx])
        
    centers = np.array(centers) # shape (k, k)
    labels = np.zeros(n, dtype=int)
    for _ in range (100):
        dists_sq = np.sum((embedding_norm[:, None, :] - centers[None, :, :])**2, axis=2)
        new_labels = np.argmin(dists_sq, axis=1)
        if np.array_equal(new_labels, labels):
            break
            
        labels = new_labels
        for c in range(k):
            cluster_points = embedding_norm[labels == c]
            if len(cluster_points) > 0:
                centers[c] = np.mean(cluster_points, axis=0)
    return labels
