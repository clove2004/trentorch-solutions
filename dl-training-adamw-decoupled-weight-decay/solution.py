
import numpy as np

from _load import load_solution

update_moments = load_solution("dl-training-adam-bias-correction").update_moments
bias_correct = load_solution("dl-training-adam-bias-correction").bias_correct


def adamw_step(
    params: list[np.ndarray],
    grads: list[np.ndarray],
    m_list: list[np.ndarray],
    v_list: list[np.ndarray],
    t: int,
    lr: float = 0.001,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    `Ridge Regression (L2)` (Classical ML) added its penalty directly
    into the LOSS, which is mathematically equivalent to adding
    `weight_decay * param` into the GRADIENT before it's used. Plain
    Adam applying L2 this way has a real, well-documented flaw: that
    decay term gets folded into m and v just like any other gradient
    signal, so it ends up scaled by Adam's own adaptive per-parameter
    denominator, weakening decay exactly where gradients have
    historically been large, the opposite of a clean, predictable
    weight-shrinkage effect.

    AdamW's fix, DECOUPLED weight decay: apply the shrinkage directly
    to the PARAMETER, entirely separately from the adaptive gradient
    update, so it always shrinks every parameter by the same
    predictable fraction, `lr * weight_decay`, regardless of that
    parameter's own gradient history.

        decayed_param = param - lr * weight_decay * param
        param_new     = decayed_param - lr * m_hat / (sqrt(v_hat) + eps)

    Reuses update_moments and bias_correct (already provided above)
    for the moment/bias-correction machinery, identical to
    Adam: full update rule's own approach.
    """
    new_params = []
    new_m_list = []
    new_v_list = []
    for param, grad, m, v in zip(params, grads, m_list, v_list):
        m_new, v_new = update_moments(m, v, grad, beta1, beta2)
        m_hat, v_hat = bias_correct(m_new, beta1, t), bias_correct(v_new, beta2, t)
        decayed_param = param - lr * weight_decay * param
        param_new = decayed_param - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_m_list.append(m_new)
        new_v_list.append(v_new)
        new_params.append(param_new)
    return new_params, new_m_list, new_v_list
