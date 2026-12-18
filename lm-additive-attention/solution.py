import numpy as np


def additive_attention(query, keys, W_q, W_k, v):
    """Returns (context (d_k,), weights (T,))."""
    # TODO
    hidden = np.tanh(query @ W_q + keys @ W_k) 
    scores = hidden @ v
    ex_scores = np.exp(scores - np.max(scores))
    weights = ex_scores / np.sum(ex_scores)
    return weights @ keys, weights
