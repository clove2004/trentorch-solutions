def joint_probability(x, parents, cpts) -> float:
    """
    Product over nodes of cpts[i][(parent values in order) + (x[i],)].
    Raise ValueError for length mismatch, wrong table rank, unnormalized rows,
    or an out-of-range value.
    """
    if not (len(x) == len(parents) == len(cpts)):
        raise ValueError()
    
    n_nodes = len(x)
    for i in range(n_nodes):
        cpt = np.asarray(cpts[i])
        p_list = parents[i]
        
        if cpt.ndim != len(p_list) + 1:
            raise ValueError()
        sums = np.sum(cpt, axis=-1)
        if not np.allclose(sums, 1.0):
            raise ValueError()
            
        if not (0 <= x[i] < cpt.shape[-1]):
            raise ValueError()
            
        for axis_idx, parent_node in enumerate(p_list):
            if not (0 <= x[parent_node] < cpt.shape[axis_idx]):
                raise ValueError()
    prob = 1.0
    for i in range (n_nodes):
        cpt = np.asarray(cpts[i])
        p_list = parents[i]
        idx = []
        for p in p_list:
            idx.append(x[p])
        idx.append(x[i])
        prob *= cpt[tuple(idx)]
    return float(prob)
