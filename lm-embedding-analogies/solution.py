import numpy as np


def solve_analogy(E: np.ndarray, vocab: list[str], a: str, b: str, c: str) -> str:
    """The word d with E[d] closest (cosine) to E[b] - E[a] + E[c], excluding a, b and c."""
    # TODO
    a_id, b_id, c_id = None, None, None
    for i in range (len(vocab)):
        if a == vocab[i] and a_id is None:
            a_id = i
        if b == vocab[i] and b_id is None:
            b_id = i
        if c == vocab[i] and c_id is None:
            c_id = i
    target = E[b_id] - E[a_id] + E[c_id]
    v_d = np.linalg.norm(target)
    def cosine(i):
        u_d = np.linalg.norm(E[i])
        if u_d == 0 or v_d == 0:
            return 0.0
        return E[i] @ target / (u_d * v_d)
    best_id, best_score = None, -np.inf
    for i in range (len(E)):
        if i != a_id and i != b_id and i != c_id:
            score = cosine(i)
            if score > best_score:
                best_id = i
                best_score = score
    return vocab[best_id]
