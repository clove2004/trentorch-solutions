
import numpy as np

from _load import load_solution

feedforward_sublayer = load_solution("txf-block-feedforward-sublayer").feedforward_sublayer
softmax_last_axis = load_solution("seq-attention-softmax-last-axis").softmax_last_axis


def moe_gate(x: np.ndarray, gate_weight: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Top-k gating: scores every expert via `x @ gate_weight.T` (shape
    `(..., num_experts)`), keeps only the `top_k` HIGHEST-scoring experts
    per token, and re-normalizes just those `top_k` scores with softmax
    (so the selected experts' weights still sum to `1`, even though most
    experts were discarded entirely). Returns `(top_indices, top_weights)`,
    both shape `(..., top_k)`.
    """
    gate_logits = x @ gate_weight.T
    top_k_indices = np.argsort(gate_logits, axis=-1)[..., -top_k:][..., ::-1]
    top_k_scores = np.take_along_axis(gate_logits, top_k_indices, axis=-1)
    top_k_weights = softmax_last_axis(top_k_scores)
    return top_k_indices, top_k_weights

def moe_ffn_forward(
    x: np.ndarray,
    gate_weight: np.ndarray,
    expert_params: list[dict],
    top_k: int,
) -> np.ndarray:
    """
    Routes every token to its own top-`k` experts (via `moe_gate`), runs
    EACH selected expert's own `[01-transformer-block/04-feedforward-sublayer]`-style
    FFN on that token, and combines the `top_k` experts' outputs via a
    WEIGHTED SUM using the gate weights. `expert_params` is a list of
    dicts, one per expert, each with `weight1`/`bias1`/`weight2`/`bias2`.
    """
    top_k_indices, top_k_weights = moe_gate(x, gate_weight, top_k)
    num_tokens, d_model = x.shape
    output = np.zeros_like(x)
    for i in range (num_tokens):
        for k in range (top_k):
            idx = top_k_indices[i, k]
            weights = top_k_weights[i, k]
            out = feedforward_sublayer(x[i], **expert_params[idx])
            output[i] += weights * out
    return output
