import numpy as np


def weisfeiler_lehman(adj, num_iterations=3):
    """Perform Weisfeiler-Lehman test iterations.

    Args:
        adj: Adjacency matrix, shape (num_nodes, num_nodes).
        num_iterations: Number of refinement iterations.

    Returns:
        Node color labels, shape (num_nodes,).
    """
    num_nodes = len(adj)
    color = np.zeros(num_nodes, dtype=int)
    for _ in range (num_iterations):
        lst_all = []
        dic = dict()
        for i in range (num_nodes):
            neighbors = np.where(adj[i, :] != 0)[0]
            a = [color[i]]
            lst = []
            for j in neighbors:
                if j != i:
                    lst.append(color[j])
            lst.sort()
            a.extend(lst)
            dic[i] = a
            if a not in lst_all:
                lst_all.append(a)
        lst_all.sort()
        for i in range (num_nodes):
            for j in range (len(lst_all)):
                if lst_all[j] == dic[i]:
                    color[i] = j
                    break
    return color
