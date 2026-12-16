
import numpy as np

from _load import load_solution

rnn_cell_forward = load_solution("seq-rnn-cell-forward").rnn_cell_forward


def bidirectional_rnn_forward(
    x_seq: np.ndarray,
    h0_forward: np.ndarray,
    h0_backward: np.ndarray,
    weight_ih_fwd: np.ndarray,
    weight_hh_fwd: np.ndarray,
    bias_ih_fwd: np.ndarray,
    bias_hh_fwd: np.ndarray,
    weight_ih_bwd: np.ndarray,
    weight_hh_bwd: np.ndarray,
    bias_ih_bwd: np.ndarray,
    bias_hh_bwd: np.ndarray,
) -> np.ndarray:
    """
    A vanilla RNN that processes `x_seq` (shape (seq_len, batch_size,
    input_size)) TWICE: once forward (position 0 to seq_len-1, exactly
    `[01-rnn-cell-forward]` applied repeatedly), and once BACKWARD
    (position seq_len-1 down to 0, its OWN separate set of weights), so
    that every position's final representation has seen BOTH everything
    before it AND everything after it in the sequence, something a
    single-direction RNN can never see (position 2's forward-only hidden
    state has no way to know what happens at position 8).

    Returns a single array of shape (seq_len, batch_size, 2*hidden_size):
    at every time step, the forward direction's hidden state CONCATENATED
    with the backward direction's hidden state AT THAT SAME ORIGINAL
    time step (not reversed back-to-front, the output must be in the
    ORIGINAL time order, even though the backward pass computed its
    values in reverse order internally).
    """
    seq_len, batch_size, _ = x_seq.shape
    hidden_size = weight_hh_fwd.shape[0]
    h_fwd_all = np.zeros((seq_len, batch_size, hidden_size), dtype=float)
    h_bwd_all = np.zeros((seq_len, batch_size, hidden_size), dtype=float)
    output = np.zeros((seq_len, batch_size, 2 * hidden_size), dtype=float)
    h_for_cur = h0_forward.copy()
    h_back_cur = h0_backward.copy()
    for i in range (seq_len):
        h_fwd_all[i] = rnn_cell_forward(x_seq[i], h_for_cur, weight_ih_fwd, weight_hh_fwd, bias_ih_fwd, bias_hh_fwd)
        h_for_cur = h_fwd_all[i].copy()
    for i in range (seq_len - 1, -1, -1):
        h_bwd_all[i] = rnn_cell_forward(x_seq[i], h_back_cur, weight_ih_bwd, weight_hh_bwd, bias_ih_bwd, bias_hh_bwd)
        h_back_cur = h_bwd_all[i].copy()
    for i in range (seq_len):
        output[i] = np.concatenate((h_fwd_all[i], h_bwd_all[i]), axis=-1)
    return output
