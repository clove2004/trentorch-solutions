import numpy as np


def compute_output_logits(
    hidden_states: np.ndarray,
    embedding_table: np.ndarray,
    tied: bool,
    output_weight: np.ndarray | None = None,
) -> np.ndarray:
    """
    Computes vocabulary logits either TIED (reusing `embedding_table` as
    the output projection, `output_weight` ignored/unused) or UNTIED
    (using the separate `output_weight` matrix), matching
    `[02-modern-transformer-architecture/09-untied-embeddings]`'s two
    functions, unified behind one `tied` flag.
    """
    if tied == True:
        logits = hidden_states @ embedding_table.T
    else:
        logits = hidden_states @ output_weight.T
    return logits


def count_output_head_parameters(vocab_size: int, d_model: int, tied: bool) -> int:
    """
    Number of ADDITIONAL parameters the output head introduces beyond the
    input embedding table: `0` when tied (no separate matrix at all),
    `vocab_size * d_model` when untied.
    """
    if tied == True:
        extra_params = 0
    else:
        extra_params = vocab_size * d_model
    return extra_params
