
import numpy as np

from _load import load_solution

output_projection = load_solution("txf-lm-output-projection").output_projection
linear_backward = load_solution("dl-training-linear-backward").linear_backward
_losses = load_solution("dl-core-cross-entropy-loss")
cross_entropy_forward = _losses.cross_entropy_forward
cross_entropy_backward = _losses.cross_entropy_backward


def compute_output_head_gradient(
    hidden_states: np.ndarray, token_ids: np.ndarray, output_weight: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    `[03-language-model-assembly/05-training-loop]`'s
    `train_output_head_one_step`, minus the weight UPDATE: computes and
    returns just the gradient and the loss, for ONE micro-batch.
    """
    logits = output_projection(hidden_states, output_weight)
    B, T, V = logits.shape

    logits_flat = logits.reshape(B * T, V)
    targets_flat = token_ids.reshape(B * T)

    loss = cross_entropy_forward(logits_flat, targets_flat)
    grad_logits = cross_entropy_backward(logits_flat, targets_flat)
    grad_logits = grad_logits.reshape(B, T, V)

    _, grad_output_weight, _ = linear_backward(grad_logits.reshape(B * T, V), hidden_states.reshape(B * T, -1), output_weight)
    return grad_output_weight, loss


def accumulate_gradients(gradients: list[np.ndarray]) -> np.ndarray:
    """
    Combines several micro-batches' gradients into ONE gradient, as if
    they'd all been computed on a single larger batch: the elementwise
    MEAN (not sum) across all the micro-batch gradients, matching a
    mean-reduced loss's own averaging convention.
    """
    return np.mean(gradients, axis=0)


def train_with_gradient_accumulation(
    micro_batches: list[tuple[np.ndarray, np.ndarray]], output_weight: np.ndarray, lr: float
) -> tuple[np.ndarray, float]:
    """
    Computes each micro-batch's OWN gradient (without updating the
    weights in between), accumulates them via `accumulate_gradients`,
    and applies exactly ONE weight update using the combined gradient,
    simulating a large batch that wouldn't otherwise fit in memory all
    at once.
    """
    gradients = []
    losses = []
    for hidden_states, token_ids in micro_batches:
        grad_output_weight, loss = compute_output_head_gradient(hidden_states, token_ids, output_weight)
        gradients.append(grad_output_weight)
        losses.append(loss)
    weights = output_weight - lr * accumulate_gradients(gradients)
    return weights, np.mean(losses)
