import numpy as np
def classical_mds(D: np.ndarray, k: int) -> np.ndarray:
    """
    Classical MDS coordinates of shape (n, k) from a distance matrix D.
    Raises ValueError when D is not a square symmetric matrix with zero
    diagonal, or when k is outside 1..n.
    """
    n = len(D)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or (not np.allclose(D, D.T)) or (not np.allclose(np.diag(D), 0)) or (not (1 <= k <= n)):
        raise ValueError()

    S = D ** 2
    ones = np.ones((n, 1))
    I = np.eye(n)
    J = I - (1/n)*(ones @ ones.T)
    B = -0.5 * J @ S @ J
    eigenvalues, eigenvectors = np.linalg.eigh(B)
    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:, ::-1]
    eigenvalues_k = eigenvalues[:k]
    eigenvectors_k = eigenvectors[:, :k]
    scores = eigenvectors_k @ np.diag(np.sqrt(np.maximum(eigenvalues_k, 0)))
    return scores
def floyd_warshall(graph: np.ndarray) -> np.ndarray:
    n = graph.shape[0]

    if graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
        raise ValueError()

    dist = graph.astype(float).copy()

    for k in range(n):
        for i in range(n):
            for j in range(n):
                dist[i, j] = min(dist[i, j],dist[i, k] + dist[k, j])
    return dist

def isomap(X: np.ndarray, n_neighbors: int, n_components: int) -> np.ndarray:
    """
    Isomap embedding of shape (n, n_components). Uses a symmetric k-nearest
    neighbor graph, Floyd-Warshall geodesics, then classical MDS. Raises
    ValueError for out-of-range arguments or a disconnected graph.
    """
    n = len(X)
    if (not (1 <= n_neighbors < n)) or (not (1 <= n_components <= n)):
        raise ValueError()
    dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    id_KNN = np.argsort(dists, axis=1)[:, 1:n_neighbors + 1]

    graph = np.full((n, n), np.inf)
    np.fill_diagonal(graph, 0)

    for i in range (n):
        graph[i, id_KNN[i]] = dists[i, id_KNN[i]]
        
    # Đảm bảo đồ thị đối xứng, A nối B thì B nối A
    graph = np.minimum(graph, graph.T) 
    graph_floy = floyd_warshall(graph)
    if np.any(np.isinf(graph_floy)):
        raise ValueError()
    return classical_mds(graph_floy, n_components)
