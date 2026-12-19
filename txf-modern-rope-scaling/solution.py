
import numpy as np

from _load import load_solution

apply_rope = load_solution("seq-embeddings-rope").apply_rope


def compute_rope_angles_scaled(seq_len: int, dim: int, scale_factor: float) -> np.ndarray:
    """
    "Position Interpolation": `[06-language-models/01-tokens-embeddings-and-attention/02-embeddings/06-rope]`'s
    `compute_rope_angles`, but with every position DIVIDED by
    `scale_factor` before computing angles, compressing an extended
    sequence length back down into the range of positions the model was
    actually trained on.

    `scale_factor = target_max_len / trained_max_len`: with this choice,
    position `target_max_len - 1` (the last position of the EXTENDED
    context) maps to angle-space position `trained_max_len - 1` (the
    last position the model actually saw during training).
    """
    positions = np.arange(seq_len, dtype=np.float64)
    scaled_positions = positions / scale_factor
    freq = 10000.0 ** (-np.arange(0, dim, 2) / dim)
    angles = scaled_positions[:, None] * freq[None, :]
    return angles
