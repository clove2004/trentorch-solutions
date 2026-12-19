import numpy as np

from _load import load_solution

linear_forward = load_solution("dl-training-linear-forward").linear_forward
swish_forward = load_solution("dl-activation-swish").swish_forward


def swiglu_ffn(
    x: np.ndarray,
    weight_gate: np.ndarray,
    weight_up: np.ndarray,
    weight_down: np.ndarray,
) -> np.ndarray:
    """
    LLaMA-style SwiGLU-gated feed-forward sublayer (no biases, matching
    real modern LLM implementations). Two SEPARATE, bias-free linear
    projections of `x` up to `d_ff`: a "gate" branch passed through
    Swish/SiLU, and an "up" branch left linear. Their ELEMENTWISE
    PRODUCT is then projected back down to `d_model`.
    """
    gate = swish_forward(linear_forward(x, weight_gate, np.zeros(weight_gate.shape[0])))
    up = linear_forward(x, weight_up, np.zeros(weight_up.shape[0]))
    hidden = gate * up 
    return linear_forward(hidden, weight_down, np.zeros(weight_down.shape[0]))
