import numpy as np


def topic_conditional(
    doc_counts: np.ndarray,
    topic_word: np.ndarray,
    topic_totals: np.ndarray,
    alpha: float,
    beta: float,
    word: int,
) -> np.ndarray:
    """
    Normalized p(z = k | rest) for one token of `word`, with the token already
    removed from the counts. Raise ValueError for shape mismatches, nonpositive
    alpha or beta, negative counts, or an out-of-range word index.
    """
    if topic_word.ndim != 2:
        raise ValueError
    K, V = topic_word.shape
    if doc_counts.shape != (K,) or topic_totals.shape != (K,) or alpha <= 0 or beta <= 0:
        raise ValueError
    if np.any(doc_counts < 0) or np.any(topic_word < 0) or np.any(topic_totals < 0):
        raise ValueError
    if not isinstance(word, (int, np.integer)) or not 0 <= word < V:
        raise ValueError
    p = (doc_counts + alpha) * (topic_word[:, word] + beta) / (topic_totals + V * beta)
    return p/np.sum(p)
