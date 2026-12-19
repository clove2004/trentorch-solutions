
import numpy as np

from _load import load_solution

build_sliding_window_mask = load_solution("txf-modern-sliding-window-attention").build_sliding_window_mask


def attention_sink_mask(seq_len: int, window_size: int, num_sink_tokens: int) -> np.ndarray:
    """
    `[05-sliding-window-attention]`'s bounded window, but with the first
    `num_sink_tokens` positions kept ALWAYS visible (subject only to
    ordinary causality, `j <= i`), regardless of how far outside the
    sliding window they'd otherwise fall.
    """
    slide_win = build_sliding_window_mask(seq_len, window_size)
    ans = np.full((seq_len, seq_len), -np.inf)
    for i in range (seq_len):
        for j in range (seq_len):
            ans[i][j] = slide_win[i][j]
            if j < num_sink_tokens and j <= i:
                ans[i][j] = 0
    return ans
