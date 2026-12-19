import numpy as np


def skipgram_pairs(token_ids: list[int], window: int) -> list[tuple[int, int]]:
    """(center, context) pairs within `window` positions, in position order."""
    # TODO
    pairs = []
    n = len(token_ids)
    for i in range (n):
        left = max(0, i - window)
        right = min(i + window, n - 1)
        for j in range (left, right + 1):
            if j != i:
                pairs.append((token_ids[i], token_ids[j]))
    return pairs


def sgns_loss(W_in: np.ndarray, W_out: np.ndarray, center, context, negatives) -> float:
    """Mean skip-gram negative-sampling loss over a batch."""
    # TODO
    vc = W_in[center] # (B, D)
    uo = W_out[context] # (B, D)
    uk = W_out[negatives] # (B, K, D)
    B, K, D = uk.shape
    losses = []
    for i in range (B):
        loss = np.logaddexp(0, -uo[i] @ vc[i])
        for k in range (K):
            loss += np.logaddexp(0, uk[i][k] @ vc[i])
        losses.append(loss)
    return np.mean(losses)
