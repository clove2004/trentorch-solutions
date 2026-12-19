
import numpy as np

from _load import load_solution

build_causal_mask = load_solution("seq-attention-causal-mask").build_causal_mask


def compute_alibi_slopes(num_heads: int) -> np.ndarray:
    """
    ALiBi's per-head slopes: a GEOMETRIC sequence starting at
    `2 ** (-8 / num_heads)`, with that same value as the common ratio,
    so slopes shrink by a fixed factor from head to head. Returns an
    array of shape `(num_heads,)`.
    """
    ratio = 2**(-8/num_heads)
    ans = np.zeros(num_heads)
    for i in range (num_heads):
        ans[i] = ratio ** (i + 1)
    return ans

def compute_alibi_bias(seq_len: int, num_heads: int) -> np.ndarray:
    """
    A per-head, per-position-pair bias: `bias[h, i, j] = -slopes[h] * (i - j)`,
    shape `(num_heads, seq_len, seq_len)`. More negative for KEY positions
    `j` further in the PAST relative to query position `i`.
    """
    slopes = compute_alibi_slopes(num_heads)
    ans = np.zeros((num_heads, seq_len, seq_len))
    for h in range (num_heads):
        for i in range (seq_len):
            for j in range (seq_len):
                ans[h][i][j] = -slopes[h] * (i - j)
    return ans

def alibi_causal_mask(seq_len: int, num_heads: int) -> np.ndarray:
    """
    Combines `compute_alibi_bias` with
    `[06-language-models/01-tokens-embeddings-and-attention/03-attention/02-causal-mask]`'s causal mask into a
    single additive mask, shape `(num_heads, seq_len, seq_len)`, ready to
    pass directly as `scaled_dot_product_attention`'s `mask` argument.
    """
    causal_mask = build_causal_mask(seq_len)
    return compute_alibi_bias(seq_len, num_heads) + causal_mask[None, :, :]
