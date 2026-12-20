def transformer_params(n_layers: int, d_model: int, vocab: int, d_ff: int | None = None, tied: bool = True) -> int:
    """Parameters of a decoder-only transformer (no biases or norms)."""
    # TODO
    if d_ff is None:
        d_ff = 4 * d_model
    transformer_all = n_layers * (4*d_model*d_model + 2 * d_model * d_ff)
    if tied == True:
        return transformer_all + d_model*vocab
    return transformer_all + 2*d_model*vocab


def training_flops(n_params: float, n_tokens: float) -> float:
    """About 6 FLOPs per parameter per token."""
    # TODO
    return 6.0 * n_params * n_tokens


def chinchilla_tokens(n_params: float) -> float:
    """Compute-optimal token count, 20 tokens per parameter."""
    # TODO
    return 20.0 * n_params
