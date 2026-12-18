import numpy as np


def make_lm_windows(token_ids: np.ndarray, block_size: int, stride: int):
    """Returns (X, Y): input windows and the same windows shifted by one token."""
    # TODO
    n = len(token_ids)
    X = []
    Y = []
    for start in range (0, n, stride):
        end = start + block_size
        if end >= n:
            break
        X.append(token_ids[start:end])
        Y.append(token_ids[start + 1: end + 1])
    if not X:
        return np.empty((0, block_size), dtype=token_ids.dtype), np.empty((0, block_size), dtype=token_ids.dtype)
    return np.asarray(X), np.asarray(Y)
