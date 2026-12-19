import numpy as np


def make_pairs(docs: list[list[str]], rng: np.random.RandomState) -> list[tuple[str, str, int]]:
    """Sentence-pair examples (a, b, label) with 50% true continuations and 50% cross-document negatives."""
    # TODO
    if len(docs) <= 1:
        raise ValueError()
    n = len(docs)
    others_per_doc = []
    for i in range (n):
        cur = []
        for j in range (n):
            if j != i:
               for c in docs[j]:
                   cur.append(c)
        others_per_doc.append(cur)
    
    ans = []
    for i in range (n):
        for k in range (len(docs[i]) - 1):
            a = docs[i][k]
            b = docs[i][k + 1]
            u = rng.random_sample()
            if u < 0.5:
                ans.append((a, b, 1))
            else:
                idx = rng.randint(len(others_per_doc[i]))
                ans.append((a, others_per_doc[i][idx], 0))
    return ans
