import numpy as np
from collections import defaultdict

def trigram_next_distribution(sentences: list[list[str]], w1: str, w2: str, alpha: float = 1.0):
    """
    Returns (vocab, probs): the sorted vocabulary (tokens seen plus
    '</s>') and the add-alpha probability of each token following the
    context (w1, w2). Sentences are padded with two '<s>' and one '</s>'.
    """
    # TODO: Count triples, read the counts for (w1, w2), smooth, normalise.
    token_set = set()
    for se in sentences:
        token_set.update(se)
    token_set.add('</s>')
    vocab = sorted(token_set)
    V = len(vocab)

    triple_counts = defaultdict(lambda :  defaultdict(int))
    for sent in sentences:
        sent_stand = ['<s>', '<s>'] + list(sent) + ['</s>']
        for i in range (len(sent_stand) - 2):
            triple_counts[(sent_stand[i], sent_stand[i + 1])][sent_stand[i + 2]] += 1
    dic = triple_counts.get((w1, w2), {})
    mau = sum(dic.values()) + V * alpha
    probs = [(dic.get(c, 0) + alpha)/mau for c in vocab]
    return vocab, np.array(probs)
