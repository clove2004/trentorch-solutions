import numpy as np


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    # TODO (optional helper): numerically stable row-wise softmax.
    lo = logits - np.max(logits, axis=1, keepdims=True)
    ex_lo = np.exp(lo)
    return ex_lo / np.sum(ex_lo, axis=1, keepdims=True)


def bigram_net_loss(W: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> float:
    """Mean negative log-likelihood of the pairs under softmax(W[x])."""
    # TODO: Look up rows, softmax, take the true column, average -log.
    probs = _softmax_rows(W[xs])
    n = len(xs)
    true_probs = probs[np.arange(n), ys]
    return np.mean(-np.log(true_probs))


def bigram_net_gradient(W: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Exact gradient of bigram_net_loss with respect to W, shape (V, V)."""
    # TODO: Subtract the one-hot target from the probabilities and scatter-add by row.
    probs = _softmax_rows(W[xs])
    n = len(xs)
    V = W.shape[0]
    one_hot = np.zeros((n, V))
    for i in range (n):
        one_hot[i, ys[i]] = 1
        
    grads = np.zeros((V, V))
    np.add.at(grads, xs, probs - one_hot)
    return grads / n


def train_bigram_net(xs: np.ndarray, ys: np.ndarray, V: int, steps: int, lr: float) -> np.ndarray:
    """Plain gradient descent from W = zeros((V, V)); returns the final W."""
    # TODO: Loop `steps` times updating W -= lr * gradient.
    weights = np.zeros((V, V))
    for _ in range (steps):
        grads = bigram_net_gradient(weights, xs, ys)
        weights -= lr * grads
    return weights
