import numpy as np


def biased_random_walk(adj, start_node, walk_length, p, q):
    """Perform a biased random walk (node2vec).

    Args:
        adj: Adjacency matrix, shape (num_nodes, num_nodes).
        start_node: Starting node index.
        walk_length: Length of the walk.
        p: Return parameter.
        q: In-out parameter.

    Returns:
        Node indices in the walk, shape (walk_length,).
    """
    walk = [start_node]
    current = walk[-1]
    prev = None
    for _ in range (walk_length - 1):
        neighbors = np.where(adj[current, :] != 0)[0]
        if len(neighbors) == 0:
            walk.append(current)
            continue 
        weights = np.zeros(len(neighbors))
        for j in range (len(neighbors)):
            x = neighbors[j]
            if prev is None or adj[prev, x] != 0:
                alpha = 1
            elif x == prev:
                alpha = 1/p 
            else:
                alpha = 1/q
            weights[j] = alpha * adj[current, x]
        weights /= np.sum(weights)
        next_node = np.random.choice(neighbors, p = weights)
        walk.append(next_node)
        current = walk[-1]
        prev = walk[-2]
    return np.array(walk, dtype=int)
