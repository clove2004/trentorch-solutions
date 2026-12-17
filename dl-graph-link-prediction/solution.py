import numpy as np


def link_prediction_score(u_emb, v_emb, method='dot'):
    """Score edge likelihood between two nodes.

    Args:
        u_emb: Node u embedding, shape (embedding_dim,).
        v_emb: Node v embedding, shape (embedding_dim,).
        method: Scoring method ('dot', 'euclidean', 'cosine').

    Returns:
        Scalar score.
    """
    if method == "dot":
        return u_emb @ v_emb
    elif method == "euclidean":
        return -np.linalg.norm(u_emb - v_emb, ord=2)
    elif method == "cosine":
        if (np.linalg.norm(u_emb, ord=2)*np.linalg.norm(v_emb, ord=2)) == 0:
            return 0.0
        return u_emb @ v_emb / (np.linalg.norm(u_emb, ord=2)*np.linalg.norm(v_emb, ord=2))
    else:
        raise ValueError()
