
import numpy as np

from _load import load_solution

rnn_cell_forward = load_solution("seq-rnn-cell-forward").rnn_cell_forward


def encode_all_hidden_states(
    x_seq: np.ndarray,
    h0: np.ndarray,
    weight_ih: np.ndarray,
    weight_hh: np.ndarray,
    bias_ih: np.ndarray,
    bias_hh: np.ndarray,
) -> np.ndarray:
    """
    Runs `[01-rnn-cell-forward]`'s rnn_cell_forward across the whole
    input sequence `x_seq` (shape (seq_len, batch_size, input_size)),
    returning EVERY step's hidden state, shape
    (seq_len, batch_size, hidden_size). This is the "encoder": in a
    classic (pre-attention) seq2seq model, ALL of these except the very
    LAST one get thrown away; get_bottleneck_context, below, keeps only
    that final one.
    """
    seq_len, batch_size, _ = x_seq.shape
    hidden_size = weight_hh.shape[0]
    output = np.zeros((seq_len, batch_size, hidden_size), dtype=float)
    h_cur = h0.copy()
    for i in range (seq_len):
        output[i] = rnn_cell_forward(x_seq[i], h_cur, weight_ih, weight_hh, bias_ih, bias_hh)
        h_cur = output[i].copy()
    return output

def get_bottleneck_context(hidden_states: np.ndarray) -> np.ndarray:
    """
    Extracts the classic seq2seq "context vector": just the LAST hidden
    state from encode_all_hidden_states's full sequence. This single,
    FIXED-size vector is all the information the decoder gets to work
    with about the ENTIRE input sequence, no matter how long it was.
    """
    return hidden_states[-1]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two arrays (flattened first): 1.0 means
    identical direction, 0.0 means orthogonal (unrelated), negative
    means pointing in substantially different directions.
    """
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    return float(np.sum(a*b)/(norm_a * norm_b))
