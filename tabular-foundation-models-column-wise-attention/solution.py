import numpy as np


def column_wise_attention(
    table: np.ndarray, w_query: np.ndarray, w_key: np.ndarray, w_value: np.ndarray
) -> np.ndarray:
    """
    Same mechanism as 01-row-wise-attention's row_wise_attention, along
    the OTHER axis: runs attention ACROSS the rows WITHIN each column,
    independently per column. A cell can be influenced by other rows'
    values in the SAME column, but never by a different column.

    Returns:
        shape (n_rows, n_cols, d_model), same shape as table.
    """
    # TODO: Transpose the first two axes of table (np.swapaxes(table,
    # 0, 1)) so columns become the leading "batch" dimension and rows
    # become the sequence attention runs over. Project and run
    # scaled_dot_product_attention (reuse 01-row-wise-attention's),
    # then transpose back to the original (n_rows, n_cols, d_model)
    # layout before returning.
    Q = table @ w_query # (n_rows, n_cols, d_model)
    K = table @ w_key   # (n_rows, n_cols, d_model)
    V = table @ w_value # (n_rows, n_cols, d_model)

    Q_t = np.transpose(Q, (1, 0, 2))
    K_t = np.transpose(K, (1, 0, 2))
    V_t = np.transpose(V, (1, 0, 2))
    out_t = scaled_dot_product_attention(Q_t, K_t, V_t)
    out = np.transpose(out_t, (1, 0, 2))
    return out
