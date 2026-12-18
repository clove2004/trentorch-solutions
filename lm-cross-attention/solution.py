import numpy as np


def cross_attention(x_dec, enc, W_q, W_k, W_v, enc_mask):
    """Returns (output (Tq, d_h), weights (Tq, Tk)) with padded encoder positions masked out."""
    # TODO
    Tq, d = x_dec.shape
    Tk, _ = enc.shape
    d, d_h = W_q.shape

    Q = x_dec @ W_q
    K = enc @ W_k
    V = enc @ W_v
    scores = Q @ K.T / np.sqrt(d_h) # (Tq, Tk)
    scores = np.where(enc_mask[None, :] == 1, scores, -np.inf)
    
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)  # (Tq, Tk)
    output = weights @ V  # (Tq, d_h)

    return output, weights
