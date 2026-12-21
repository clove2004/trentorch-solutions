import numpy as np
from collections import Counter

def n_grams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

def modified_precision(candidate: list[str], references: list[list[str]], n: int) -> float:
    """Clipped n-gram precision of the candidate against the references."""
    cand = n_grams(candidate, n)
    total = sum(cand.values())
    if total == 0:
        return 0.0
    max_ref = Counter()
    for ref in references:
        for gram, c in n_grams(ref, n).items():
            max_ref[gram] = max(max_ref[gram], c)
    clip = 0;
    for gram, c in cand.items():
        clip += min(max_ref[gram], c)
    return clip / total


def bleu(candidate: list[str], references: list[list[str]], max_n: int = 4) -> float:
    """Sentence BLEU with brevity penalty and no smoothing."""
    prec = []
    for n in range (1, max_n + 1):
        prec.append(modified_precision(candidate, references, n))
    if min(prec) == 0:
        return 0.0
    c = len(candidate)
    r = min((len(ref) for ref in references), key=lambda l: (abs(l - c), l))
    if c > r:
        BP = 1
    else:
        BP = np.exp(1 - r / c)
    return BP * np.exp(np.mean(np.log(prec)))
