import numpy as np


def char_ngrams(word: str, n_min: int, n_max: int) -> list[str]:
    """Character n-grams of '<word>' for n in [n_min, n_max], then the wrapped word itself."""
    # TODO
    ans = []
    word_std = '<' + word + '>'
    L = len(word_std)
    for n in range (n_min, n_max + 1):
        if n > L:
            break  
        for start in range(L):
            end = start + n
            if end > L:
                break 
            ans.append(word_std[start:end])
    if L > n_max or L < n_min:
        ans.append(word_std)
    return ans


def subword_embedding(word: str, table: dict, n_min: int, n_max: int, dim: int) -> np.ndarray:
    """Mean of the table vectors for the word's known n-grams (zeros if none)."""
    # TODO
    g_w = char_ngrams(word, n_min, n_max)
    vectors = [table[g] for g in g_w if g in table]
    if not vectors:
        return np.zeros(dim)
    
    return np.mean(vectors, axis=0)
