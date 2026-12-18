import numpy as np


def bigram_counts(words: list[str]) -> tuple[np.ndarray, list[str]]:
    """
    Returns (counts, itos). `itos` is ['.'] plus the sorted distinct
    characters of all words. counts[i, j] is how often itos[j] directly
    followed itos[i] when every word is wrapped as '.' + word + '.'.
    """
    # TODO: Build itos and a symbol -> index map.
    # TODO: Walk the adjacent pairs of each wrapped word and count them.
    chars = set()
    for w in words:
        chars.update(w)
    itos = ['.'] + sorted(chars)
    stoi = {ch: i for i, ch in enumerate(itos)}
    V = len(itos)
    counts = np.zeros((V, V), dtype=int)
    for w in words:
        w_cur = '.' + w + '.'
        for t in range (len(w_cur) - 1):
            counts[stoi[w_cur[t]], stoi[w_cur[t + 1]]] += 1
    return counts, itos
