import numpy as np


def train_linear_regression_production(
    input: np.ndarray,
    target: np.ndarray,
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Mini-batch gradient descent, reusing mse_gradient / gd_step per batch
    instead of once per epoch over the full dataset.

    seed: pass a fixed integer to make training reproducible run to run.
    Leave as None for a genuinely random shuffle order.
    """
    # TODO: Each epoch, shuffle the sample order, split into batches of
    # batch_size, and take one gradient step per batch (not per epoch).
    # The last batch may be smaller -- handle that without crashing.
    # Build the RNG (np.random.default_rng(seed)) ONCE, before the epoch
    # loop -- not inside it. Re-creating it every epoch would give every
    # epoch the identical shuffle order.
    rng = np.random.default_rng(seed)
    n, in_features = input.shape
    target = target.reshape(n, 1)
    weight = np.zeros((1, in_features), dtype=float)
    bias = np.zeros((1,), dtype=float)
    for _ in range (epochs):
        indices = rng.permutation(n)
        for start in range (0, n, batch_size):
            end = min(start + batch_size, n)
            batch_x, batch_y = input[indices[start:end]], target[indices[start:end]]
            grad_w, grad_b = mse_gradient(batch_x, weight, bias, batch_y)
            weight, bias = gd_step(weight, bias, grad_w, grad_b, lr)
    return weight, bias
