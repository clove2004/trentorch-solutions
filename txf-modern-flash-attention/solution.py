import numpy as np


def flash_attention(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    block_size: int,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Computes the exact same result as
    `[06-language-models/01-tokens-embeddings-and-attention/03-attention/01-scaled-dot-product-attention]`'s
    `scaled_dot_product_attention`, WITHOUT ever materializing the full
    `(seq_len_q, seq_len_k)` attention weight matrix: processes `key`/
    `value` in chunks of `block_size` along the key axis, maintaining a
    running max, running softmax denominator, and running (unnormalized)
    output, using the "online softmax" update rule.
    """
    leading_shape = query.shape[:-2]
    Nq, d_k = query.shape[-2], query.shape[-1]
    Nk = key.shape[-2]
    d_v = value.shape[-1]

    running_max = np.full((*leading_shape, Nq, 1), -np.inf)
    running_sum = np.zeros((*leading_shape, Nq, 1))
    running_output = np.zeros((*leading_shape, Nq, d_v))

    scale = 1.0 / np.sqrt(d_k)

    for start in range(0, Nk, block_size):
        end = min(start + block_size, Nk)
        k_chunk = key[..., start:end, :]
        v_chunk = value[..., start:end, :]

        scores = (query @ np.swapaxes(k_chunk, -1, -2)) * scale
        if mask is not None:
            mask_chunk = mask[..., start:end]
            if np.issubdtype(mask_chunk.dtype, np.floating):
                scores = scores + mask_chunk
            else:
                scores = np.where(mask_chunk, -np.inf, scores)

        chunk_max = np.max(scores, axis=-1, keepdims=True)
        m_new = np.maximum(running_max, chunk_max)

        correction = np.exp(running_max - m_new)
        correction = np.where(np.isneginf(m_new), 0.0, correction)

        running_sum = correction * running_sum
        running_output = correction * running_output

        probs = np.exp(scores - m_new)
        probs = np.where(np.isneginf(m_new), 0.0, probs)

        running_sum = running_sum + np.sum(probs, axis=-1, keepdims=True)
        running_output = running_output + probs @ v_chunk
        running_max = m_new

    safe_sum = np.where(running_sum == 0, 1.0, running_sum)
    output = running_output / safe_sum
    return np.where(running_sum == 0, 0.0, output)
