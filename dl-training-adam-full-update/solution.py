
import numpy as np

from _load import load_solution

update_moments = load_solution("dl-training-adam-bias-correction").update_moments
bias_correct = load_solution("dl-training-adam-bias-correction").bias_correct


def adam_step(
    params: list[np.ndarray],
    grads: list[np.ndarray],
    m_list: list[np.ndarray],
    v_list: list[np.ndarray],
    t: int,
    lr: float = 0.001,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    Assembles Adam's full update, one parameter at a time:

    1. Update both moments (Adam: bias-corrected moment estimates'
       update_moments, already provided above).
    2. Bias-correct both (bias_correct, already provided above),
       using `t` (the 1-indexed step count).
    3. Update the parameter using the CORRECTED moments:

           param_new = param - lr * m_hat / (sqrt(v_hat) + eps)

       `m_hat` (the corrected mean gradient) plays the role
       `SGD + Momentum`'s velocity played, driving the STEP DIRECTION.
       `sqrt(v_hat)` (the corrected root-mean-square gradient
       magnitude) divides that step, shrinking it for parameters whose
       gradients have been consistently LARGE, and allowing a
       relatively bigger step for parameters whose gradients have been
       consistently small, an ADAPTIVE, per-parameter learning rate.
       `eps` (tiny, e.g. 1e-8) exists purely to avoid dividing by
       exactly zero if v_hat ever collapses to 0.

    Returns (new_params, new_m_list, new_v_list), all as new lists.
    """
    new_params = []
    new_m_list = []
    new_v_list = []
    for param, grad, m, v in zip(params, grads, m_list, v_list):
        m_new, v_new = update_moments(m, v, grad, beta1, beta2)
        m_hat, v_hat = bias_correct(m_new, beta1, t), bias_correct(v_new, beta2, t)
        param_new = param - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_m_list.append(m_new)
        new_v_list.append(v_new)
        new_params.append(param_new)
    return new_params, new_m_list, new_v_list
