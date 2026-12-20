# Output projection to vocab logits

Beginner | transformers | nlp

### The problem, from first principles

Every piece built in `[01-transformer-block]` and `[02-modern-transformer-architecture]` operates entirely in `d_model`-dimensional space: `[01-transformer-block/07-stack-blocks]`'s final output is a `(seq_len, d_model)` tensor, a refined vector at every position. To actually predict the NEXT token, that `d_model`-sized vector has to become a score for EVERY word in the vocabulary, `vocab_size` numbers instead of `d_model` numbers, one per candidate next word. This is exactly the same "project up to a different size" operation `[04-seq-modeling/02-embeddings/01-token-embedding-lookup]`'s embedding table performed in REVERSE (id-to-vector there, vector-to-id-scores here), and `[02-modern-transformer-architecture/09-untied-embeddings]` already built and named both directions of this exact operation.

### From theory to code

Implement `output_projection(hidden_states, output_weight)`, an ordinary linear projection (no bias, matching real LLM implementations) from `d_model` up to `vocab_size`.

### Constraints

- `output_weight` has shape `(vocab_size, d_model)`; the projection is `hidden_states @ output_weight.T`.
- No bias term: matches how modern LLM output heads are typically implemented (and how `[02-modern-transformer-architecture/09-untied-embeddings]`'s functions were already built).
- Works for any number of leading batch/sequence dimensions on `hidden_states`.

### Hints

<details>
<summary>Hint 1</summary>

`return hidden_states @ output_weight.T`, identical to `[09-untied-embeddings]`'s `output_projection_untied`. This question exists to give the operation its own, LM-assembly-specific name and place in the pipeline being built up across this track.

</details>
