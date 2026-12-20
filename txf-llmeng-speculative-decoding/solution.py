
import numpy as np

from _load import load_solution

greedy_decode = load_solution("txf-lm-greedy-decoding").greedy_decode
full_lm_forward = load_solution("txf-lm-full-forward-pass").full_lm_forward
build_causal_mask = load_solution("seq-attention-causal-mask").build_causal_mask


def speculative_decode_step(
    token_ids: np.ndarray,
    draft_embedding_table: np.ndarray,
    draft_blocks_params: list[dict],
    draft_num_heads: int,
    draft_tied: bool,
    draft_output_weight: np.ndarray | None,
    target_embedding_table: np.ndarray,
    target_blocks_params: list[dict],
    target_num_heads: int,
    target_tied: bool,
    target_output_weight: np.ndarray | None,
    num_draft_tokens: int,
) -> tuple[np.ndarray, int]:
    """
    Speculative decoding, one draft-and-verify round: a small, cheap
    "draft" model greedily proposes `num_draft_tokens` tokens
    (`[07-greedy-decoding]`), then a single forward pass of the larger
    "target" model VERIFIES every proposed token AT ONCE (one parallel
    forward pass over the whole draft, instead of `num_draft_tokens`
    separate autoregressive steps). Accepted tokens are exactly those
    where the target model's own greedy choice AGREES with the draft's
    proposal, in order, starting from the first proposed token; the
    first DISAGREEMENT is corrected to the target's own choice, and
    everything after it is discarded.

    Returns `(accepted_token_ids, num_accepted)`.
    """
    seq_len = token_ids.shape[-1]
    draft_sequence = greedy_decode(token_ids, draft_embedding_table, draft_blocks_params, draft_num_heads, draft_tied, draft_output_weight, num_draft_tokens)
    
    mask = build_causal_mask(draft_sequence.shape[-1])
    target_logits = full_lm_forward(draft_sequence, target_embedding_table, target_blocks_params, target_num_heads, target_tied, target_output_weight, mask)

    end = draft_sequence.shape[-1]
    num_accepted = num_draft_tokens
    for i in range (num_draft_tokens):
        cur_token = np.argmax(target_logits[..., seq_len - 1 + i, :], axis=-1)
        if draft_sequence[..., seq_len + i] != cur_token:
            draft_sequence[..., seq_len + i] = cur_token
            end = seq_len + i + 1
            num_accepted = i
            break 
    return draft_sequence[..., :end], num_accepted
