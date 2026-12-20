
import numpy as np

from _load import load_solution

char_tokenize = load_solution("seq-tokenization-whitespace-char").char_tokenize
_vocab_module = load_solution("seq-tokenization-vocabulary-building")
build_vocabulary = _vocab_module.build_vocabulary
encode_with_unk = _vocab_module.encode_with_unk
build_inverse_vocab = load_solution("seq-tokenization-encode-decode-roundtrip").build_inverse_vocab

embedding_forward = load_solution("seq-embeddings-token-embedding-lookup").embedding_forward
sinusoidal_positional_encoding = load_solution("seq-embeddings-sinusoidal-positional-encoding").sinusoidal_positional_encoding
combine_embeddings = load_solution("seq-embeddings-combine-token-positional").combine_embeddings

stack_transformer_blocks = load_solution("txf-block-stack-blocks").stack_transformer_blocks
build_causal_mask = load_solution("seq-attention-causal-mask").build_causal_mask
train_output_head = load_solution("txf-lm-training-loop").train_output_head
greedy_decode = load_solution("txf-lm-greedy-decoding").greedy_decode


def build_char_vocab(corpus_text: str) -> dict[str, int]:
    """
    `[06-language-models/01-tokens-embeddings-and-attention/01-tokenization/01-whitespace-char-tokenizer]`'s
    `char_tokenize` + `[02-vocabulary-building]`'s `build_vocabulary`,
    composed: a character-level vocabulary built directly from the
    corpus's own characters.
    """
    return build_vocabulary([char_tokenize(corpus_text)])


def encode_char_text(text: str, vocab: dict[str, int]) -> list[int]:
    """Character-tokenize `text` and encode it against `vocab`."""
    tokens = char_tokenize(text)
    return encode_with_unk(tokens, vocab)


def decode_char_ids(ids: list[int], vocab: dict[str, int]) -> str:
    """
    The inverse of `encode_char_text`: turns token ids back into
    characters and joins them (no spaces, unlike
    `[05-encode-decode-roundtrip]`'s whitespace-token `decode`).
    """
    inverse_vocab = build_inverse_vocab(vocab)
    ans = []
    for i in range (len(ids)):
        ans.append(inverse_vocab[ids[i]])
    return "".join(ans)


def init_tiny_lm_params(vocab_size: int, d_model: int, d_ff: int, num_blocks: int, seed: int):
    """
    Randomly initializes a tiny language model's parameters: an
    embedding table, `num_blocks` Transformer blocks' worth of
    parameters (LayerNorm gammas start at `1`, betas and biases at `0`,
    matching real initialization conventions), and an output projection
    matrix. Returns `(embedding_table, blocks_params, output_weight)`.
    """
    rng = np.random.default_rng(seed)
    scale = 0.02
    embedding_table = rng.standard_normal((vocab_size, d_model)) * scale
    blocks_params = []
    for _ in range(num_blocks):
        blocks_params.append(
            dict(
                weight_o=rng.standard_normal((d_model, d_model)) * scale,
                bias_o=np.zeros(d_model),
                ffn_weight1=rng.standard_normal((d_ff, d_model)) * scale,
                ffn_bias1=np.zeros(d_ff),
                ffn_weight2=rng.standard_normal((d_model, d_ff)) * scale,
                ffn_bias2=np.zeros(d_model),
                gamma1=np.ones(d_model),
                beta1=np.zeros(d_model),
                gamma2=np.ones(d_model),
                beta2=np.zeros(d_model),
            )
        )
    output_weight = rng.standard_normal((vocab_size, d_model)) * scale
    return embedding_table, blocks_params, output_weight


def compute_hidden_states(
    token_ids: np.ndarray, embedding_table: np.ndarray, blocks_params: list[dict], num_heads: int, mask: np.ndarray
) -> np.ndarray:
    """
    `[03-language-model-assembly/04-full-forward-pass]`'s pipeline, up
    to (but NOT including) the final output projection: token embedding
    lookup, positional encoding, and the stack of Transformer blocks.
    """
    token_emb = embedding_forward(token_ids, embedding_table)
    seq_len, d_module = token_emb.shape[-2], token_emb.shape[-1]
    pos = sinusoidal_positional_encoding(seq_len, d_module)
    comb_emb = combine_embeddings(token_emb, pos)
    return stack_transformer_blocks(comb_emb, num_heads, blocks_params, mask)
    

def train_tiny_char_lm(
    corpus_text: str,
    d_model: int,
    d_ff: int,
    num_heads: int,
    num_blocks: int,
    lr: float,
    num_steps: int,
    num_generated_chars: int,
    seed: int,
) -> dict:
    """
    The capstone: builds a character-level vocabulary from `corpus_text`,
    initializes a tiny randomly-weighted Transformer, computes its hidden
    states, trains its output head via `[05-training-loop]`'s
    `train_output_head` (the same honestly-scoped "train the last layer,
    treat the rest as fixed" approach that question established), then
    generates `num_generated_chars` new characters via
    `[07-greedy-decoding]`'s `greedy_decode` and decodes them back to text.

    Returns a dict with `vocab`, `loss_history`, `trained_output_weight`,
    and `generated_text`.
    """
    vocab = build_char_vocab(corpus_text)
    vocab_size = len(vocab)
    token_ids = np.array(encode_char_text(corpus_text, vocab))[None, :]
    embedding_table, blocks_params, output_weight = init_tiny_lm_params(vocab_size, d_model, d_ff, num_blocks, seed)
    mask = build_causal_mask(len(token_ids))
    hidden_state = compute_hidden_states(token_ids, embedding_table, blocks_params, num_heads, mask)
    trained_output_weight, losses = train_output_head(hidden_state, token_ids, output_weight, lr, num_steps)
    generated_ids = greedy_decode(token_ids, embedding_table, blocks_params, num_heads, False, trained_output_weight, num_generated_chars)
    generated_text = decode_char_ids(generated_ids[0].tolist(), vocab)
    return {
        'vocab':vocab,
        'loss_history':losses,
        'trained_output_weight':trained_output_weight,
        'generated_text':generated_text,
    }
