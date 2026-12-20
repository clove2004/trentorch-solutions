
import numpy as np

from _load import load_solution

full_lm_forward = load_solution("txf-lm-full-forward-pass").full_lm_forward
build_causal_mask = load_solution("seq-attention-causal-mask").build_causal_mask


def _log_softmax(logits_row: np.ndarray) -> np.ndarray:
    shifted = logits_row - np.max(logits_row)
    return shifted - np.log(np.sum(np.exp(shifted)))


def sequence_log_prob(
    token_ids: np.ndarray,
    token_embedding_table: np.ndarray,
    blocks_params: list[dict],
    num_heads: int,
    tied: bool,
    output_weight: np.ndarray | None,
) -> float:
    """
    The TOTAL log-probability the model assigns to `token_ids` under
    next-token prediction: the sum, over every position, of the log
    probability assigned to the token that actually comes next (the
    exact opposite sign of `[03-next-token-cross-entropy]`'s loss, which
    averages NEGATIVE log-probabilities instead of summing positive
    ones).
    """
    seq = np.asarray(token_ids)
    if seq.ndim == 1:
        seq = seq[None, :]
    L = seq.shape[-1]
    if L < 2:
        return 0.0
    mask = build_causal_mask(L)
    logits = full_lm_forward(seq, token_embedding_table, blocks_params,num_heads, tied, output_weight, mask)
    total_log_prob = 0.0
    for t in range(L - 1):
        log_probs = _log_softmax(logits[0, t])
        next_token = int(seq[0, t + 1])
        total_log_prob += log_probs[next_token]
    return float(total_log_prob)

def beam_search_decode(
    token_ids: np.ndarray,
    token_embedding_table: np.ndarray,
    blocks_params: list[dict],
    num_heads: int,
    tied: bool,
    output_weight: np.ndarray | None,
    num_new_tokens: int,
    beam_width: int,
) -> np.ndarray:
    """
    Beam search: maintains `beam_width` candidate sequences (a "beam")
    simultaneously, instead of `[07-greedy-decoding]`'s single running
    sequence. At every step, expands EVERY current beam by its own top
    `beam_width` next-token candidates, pools ALL of those expansions
    together, and keeps only the globally top `beam_width` by CUMULATIVE
    log-probability, before expanding again. Returns the single
    highest-scoring completed sequence after `num_new_tokens` steps.

    `beam_width=1` must reduce EXACTLY to `[07-greedy-decoding]`'s
    `greedy_decode` (only one beam ever survives, and it must always be
    the single highest-scoring continuation, i.e. the argmax).
    """
    orig = np.asarray(token_ids)
    orig_shape = orig.shape
    initial = orig.reshape(-1).tolist()
    beams = [(initial, 0.0)]

    for _ in range (num_new_tokens):
        candidates = []
        for seq, score in beams:
            seq_arr = np.array(seq).reshape(1, -1)
            seq_len = seq_arr.shape[-1]
            mask = build_causal_mask(seq_len)

            logits = full_lm_forward(seq_arr, token_embedding_table, blocks_params, num_heads, tied, output_weight, mask)

            last_logits = logits[0, -1, :]
            log_probs = _log_softmax(last_logits)
            top_k = np.argsort(log_probs)[-beam_width:]
            for to in top_k:
                new_seq = seq + [int(to)]
                new_score = score + float(log_probs[to])
                candidates.append((new_seq, new_score))
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_width]
    best_seq, best_score = max(beams, key=lambda x: x[1])
    out = np.array(best_seq)
    if len(orig_shape) == 2:
        return out.reshape(1, -1)
    return out
