def precision_at_k(ranked: list, relevant, k: int) -> float:
    """
    ranked: item ids, best first.
    relevant: collection of relevant item ids.

    Returns:
        fraction of the top k slots that hold relevant items (0.0 if k <= 0).
    """
    # TODO: Count hits in ranked[:k] and divide by k.
    if k <= 0:
        return 0.0
    rank_k = ranked[:k]
    a = 0
    relevant = set(relevant)
    for i in rank_k:
        if i in relevant:
            a += 1
    return a/k


def recall_at_k(ranked: list, relevant, k: int) -> float:
    """
    Returns:
        fraction of all relevant items found in the top k
        (0.0 if there are no relevant items or k <= 0).
    """
    # TODO: Same hit count, different denominator.
    relevant = set(relevant)
    if k <= 0 or len(relevant) == 0:
        return 0.0
    rank_k = ranked[:k]
    a = 0
    for i in rank_k:
        if i in relevant:
            a += 1
    return a/len(relevant)
