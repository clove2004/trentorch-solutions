import numpy as np


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    """
    Empirical mutual information in bits between two discrete 1-D arrays.
    Raise ValueError if the inputs are not 1-D with the same length.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Inputs must be 1-D arrays.")
    if len(a) != len(b):
        raise ValueError("Inputs must have the same length.")
    n = len(a)
    if n == 0:
        return 0.0
    vals_a, counts_a = np.unique(a, return_counts=True)
    vals_b, counts_b = np.unique(b, return_counts=True)
    pairs = np.stack((a, b), axis=1)
    unique_pairs, counts_pairs = np.unique(pairs, axis=0, return_counts=True)
    mi = 0.0
    for pair, count_pair in zip(unique_pairs, counts_pairs):
        val_a, val_b = pair
        p_ab = count_pair / n
        
        p_a = counts_a[np.where(vals_a == val_a)[0][0]] / n
        p_b = counts_b[np.where(vals_b == val_b)[0][0]] / n
        
        mi += p_ab * np.log2(p_ab / (p_a * p_b))
        
    return max(mi, 0.0)


def chow_liu_tree(X: np.ndarray) -> list[tuple[int, int]]:
    """
    Maximum spanning tree over the columns of X, weighted by mutual information.
    Return sorted (i, j) tuples with i < j. Raise ValueError if X is not 2-D.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError()
    if X.shape[1] == 1:
        return []
    n_samples, d = X.shape
    W = np.zeros((d, d))
    for i in range (d):
        for j in range (i + 1, d):
            W[i][j] = W[j][i] = mutual_information(X[:, i], X[:, j])
    # 3. Thuật toán Prim tìm Maximum Spanning Tree
    edges = []
    visited = [False] * d
    visited[0] = True
    
    for _ in range(d - 1):
        best_weight = -np.inf
        best_u = -1
        best_v = -1
        
        for u in range(d):
            if visited[u]:
                for v in range(d):
                    if not visited[v]:
                        if W[u][v] > best_weight:
                            best_weight = W[u][v]
                            best_u = u
                            best_v = v
        
        i, j = min(best_u, best_v), max(best_u, best_v)
        edges.append((i, j))
        
        visited[best_v] = True
        
    edges.sort()
    return edges
