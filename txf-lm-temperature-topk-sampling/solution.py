
import numpy as np

from _load import load_solution

softmax_last_axis = load_solution("seq-attention-softmax-last-axis").softmax_last_axis
full_lm_forward = load_solution("txf-lm-full-forward-pass").full_lm_forward
build_causal_mask = load_solution("seq-attention-causal-mask").build_causal_mask


def scale_and_filter_logits(logits_row: np.ndarray, temperature: float, top_k: int | None) -> np.ndarray:
    """
    Divides `logits_row` by `temperature` (`[02-modern-transformer-architecture/10-logit-scaling]`'s
    style of scaling, but user-controlled here rather than fixed by
    `d_model`: temperature < 1 sharpens the distribution, > 1 flattens
    it), then, if `top_k` is given, masks every logit OUTSIDE the `top_k`
    highest-scoring positions to `-inf` (so they get exactly `0`
    probability after softmax).
    """
    scaled = logits_row / temperature
    if top_k is not None:
        top_k_indices = np.argsort(scaled)[-top_k:]
        mask = np.full_like(scaled, -np.inf)
        mask[top_k_indices] = scaled[top_k_indices]
        scaled = mask

    return scaled


def sample_next_token(logits_row: np.ndarray, temperature: float, top_k: int | None, rng: np.random.RandomState) -> int:
    """
    Applies `scale_and_filter_logits`, converts to a probability
    distribution via `[06-language-models/01-tokens-embeddings-and-attention/03-attention/03-softmax-last-axis]`'s
    `softmax_last_axis`, and draws ONE token id from that distribution
    using `rng.choice`.
    """
    scaled = scale_and_filter_logits(logits_row, temperature, top_k)
    probs = softmax_last_axis(scaled)
    next_token = rng.choice(len(probs), p = probs)
    return int(next_token)

def sample_decode(
    token_ids: np.ndarray,
    token_embedding_table: np.ndarray,
    blocks_params: list[dict],
    num_heads: int,
    tied: bool,
    output_weight: np.ndarray | None,
    num_new_tokens: int,
    temperature: float,
    top_k: int | None,
    rng: np.random.RandomState,
) -> np.ndarray:
    """
    `[07-greedy-decoding]`'s autoregressive generation loop, with
    `sample_next_token` in place of `argmax`. Assumes `token_ids` has
    batch size `1` (shape `(1, seq_len)`).
    """
    cur_token = token_ids.copy()
    for _ in range (num_new_tokens):
        mask = build_causal_mask(len(cur_token))
        logits = full_lm_forward(cur_token, token_embedding_table, blocks_params, num_heads, tied, output_weight, mask)
        next_token = []
        for b in range (logits.shape[0]):
            last_logits = logits[b, -1, :]
            next_token.append(sample_next_token(last_logits, temperature, top_k, rng))
        next_token = np.array(next_token).reshape(-1, 1)
        cur_token = np.concatenate([cur_token, next_token], axis=1)
    return cur_token
