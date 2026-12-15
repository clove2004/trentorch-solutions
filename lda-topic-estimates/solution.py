import numpy as np


def lda_estimates(doc_topic: np.ndarray, topic_word: np.ndarray, alpha: float, beta: float):
    """
    Returns (theta, phi): theta (D, K) document-topic mixtures and phi (K, V)
    topic-word distributions, both smoothed by the Dirichlet priors.
    Raise ValueError for shape mismatches, nonpositive priors, or negative counts.
    """
    if np.any(doc_topic < 0) or np.any(topic_word < 0) or alpha <= 0 or beta <= 0:
        raise ValueError()
    if doc_topic.ndim != 2 or topic_word.ndim != 2 or doc_topic.shape[1] != topic_word.shape[0]:
        raise ValueError()
    K = doc_topic.shape[1]
    V = topic_word.shape[1]
    theta = (doc_topic + alpha) / (np.sum(doc_topic, axis=1, keepdims=True) + K*alpha)
    phi = (topic_word + beta) / (np.sum(topic_word, axis=1, keepdims=True) + V*beta)
    return theta, phi
