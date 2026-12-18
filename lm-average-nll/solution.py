import numpy as np


def average_nll(words: list[str], probs: np.ndarray, itos: list[str]) -> float:
    """
    Mean negative log-probability (natural log) of every adjacent pair of
    the words, each wrapped as '.' + word + '.'.
    """
    # TODO: Collect row/column indices of all pairs, look up probs, average.
    stoi = {ch: i for i, ch in enumerate(itos)}
    ans = []
    for w in words:
        w_cur = '.' + w + '.'
        for t in range (len(w_cur) - 1):
            ans.append(-np.log(probs[stoi[w_cur[t]], stoi[w_cur[t + 1]]]))
    return float(np.mean(ans))
