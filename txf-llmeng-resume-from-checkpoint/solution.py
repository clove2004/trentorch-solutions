
import numpy as np

from _load import load_solution

adam_step = load_solution("dl-training-adam-full-update").adam_step


def save_checkpoint(params: list[np.ndarray], m_list: list[np.ndarray], v_list: list[np.ndarray], t: int) -> dict:
    """
    A checkpoint that saves EVERYTHING needed to resume training
    identically to an uninterrupted run: not just `params`, but also
    Adam's own per-parameter moving averages `m_list`/`v_list` and the
    step counter `t` (needed for Adam's bias correction).
    """
    params_t = [p.copy() for p in params]
    m_list_t = [m.copy() for m in m_list]
    v_list_t = [v.copy() for v in v_list]
    return {
        'params': params_t,
        'm_list': m_list_t,
        'v_list': v_list_t,
        't': t
    }


def train_n_steps(
    params: list[np.ndarray],
    m_list: list[np.ndarray],
    v_list: list[np.ndarray],
    t: int,
    grads_sequence: list[list[np.ndarray]],
    lr: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int]:
    """
    Runs `[05-deep-learning/02-training-and-sequence-models/01-optimizers/04-adam-full-update]`'s
    `adam_step` once per entry in `grads_sequence`, threading `params`,
    `m_list`, `v_list`, and `t` through each successive call.
    """
    for grads in grads_sequence:
        params, m_list, v_list = adam_step(params, grads, m_list, v_list, t, lr)
        t += 1
    return params, m_list, v_list, t

def resume_from_full_checkpoint(
    checkpoint: dict, grads_sequence: list[list[np.ndarray]], lr: float
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int]:
    """
    Resumes training from a FULL checkpoint (params AND optimizer
    state), continuing `grads_sequence` exactly as if training had never
    been interrupted.
    """
    return train_n_steps(checkpoint["params"], checkpoint["m_list"], checkpoint["v_list"], checkpoint["t"], grads_sequence, lr)


def resume_from_weights_only(
    params: list[np.ndarray], grads_sequence: list[list[np.ndarray]], lr: float
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int]:
    """
    The WRONG way to resume: restores only `params`, and reinitializes
    `m_list`/`v_list` to zero and `t` to `1`, as if training were
    starting completely fresh, losing every bit of Adam's accumulated
    per-parameter history.
    """
    m_list = [np.zeros_like(p) for p in params]
    v_list = [np.zeros_like(p) for p in params]
    return train_n_steps(params, m_list, v_list, 1, grads_sequence, lr)
