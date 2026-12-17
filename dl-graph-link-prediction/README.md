# Link Prediction

Intermediate | deep-learning | graph-neural-networks | link-prediction

### The problem, from first principles

Link prediction predicts missing or future edges in a graph. Given node embeddings h_u and h_v, score the likelihood of an edge. Common scorers: dot product, Euclidean distance, or MLP.

$$s(u, v) = h_u^T h_v$$

### From theory to code

Implement:

```python
link_prediction_score(u_emb, v_emb, method='dot')
```

Scores edge likelihood between two nodes.

### Constraints

- u_emb, v_emb shape: (embedding_dim,).
- method in ('dot', 'euclidean', 'cosine').
- Return: scalar score.
