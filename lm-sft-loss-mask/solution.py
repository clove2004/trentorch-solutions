import numpy as np


def response_mask(prompt_lens: np.ndarray, seq_lens: np.ndarray, T: int) -> np.ndarray:
    """(B, T) boolean mask, True where prompt_lens[b] <= t < seq_lens[b]."""
    B = len(prompt_lens)
    mask = np.zeros((B, T), dtype=bool)
    for b in range (B):
        for t in range (prompt_lens[b], min(T, seq_lens[b])):
            mask[b, t] = True
    return mask


def sft_loss(logits: np.ndarray, token_ids: np.ndarray, prompt_lens: np.ndarray, seq_lens: np.ndarray) -> float:
    """
    Mean next-token NLL over response tokens only. logits[b, t] predicts
    token_ids[b, t + 1].
    """
    B, T, V = logits.shape
    mask = response_mask(prompt_lens, seq_lens, T)[:, 1:]
    logits_shift = logits[:, :-1] - np.max(logits[:, :-1], axis=-1, keepdims=True)
    log_probs = logits_shift - np.log(np.sum(np.exp(logits_shift), axis=-1, keepdims=True))
    targets = token_ids[:, 1:]
    picked = np.zeros((B, T - 1))
    for i in range (B):
        for j in range (T - 1):
            picked[i, j] = log_probs[i][j][targets[i][j]]
    return -np.sum(picked * mask)/np.sum(mask)
