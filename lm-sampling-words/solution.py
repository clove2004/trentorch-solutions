import numpy as np


def sample_word(probs: np.ndarray, itos: list[str], rng: np.random.RandomState, max_len: int = 50) -> str:
    """
    Generates one word by walking the bigram table from the boundary
    symbol, one `rng.random_sample()` per step, until the boundary is
    drawn or `max_len` characters exist.
    """
    # TODO: Draw by inverse-transform sampling from the current row.
    idx = 0
    chars = []
    V = len(itos)

    while len(chars) < max_len:
        u = rng.random_sample()
        next_idx = None
        cdf = np.zeros_like(probs[idx])
        cdf[0] = probs[idx][0]
        if cdf[0] > u:
            next_idx = 0
        for i in range (1, len(cdf)):
            cdf[i] = probs[idx][i] + cdf[i - 1]
            if next_idx is None and cdf[i] > u:
                next_idx = i
                break
        if next_idx == 0:
            break 
        if next_idx is None:
            next_idx = V - 1
        chars.append(itos[next_idx])
        idx = next_idx
    return ''.join(chars)
