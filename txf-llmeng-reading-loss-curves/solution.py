import numpy as np
def detect_loss_spikes(loss_history: list[float], window: int, spike_ratio: float) -> list[int]:
    """
    Flags every step (by index) whose loss is more than `spike_ratio`
    TIMES the average of the preceding `window` steps' losses, an early
    warning sign of training instability (a real gradient explosion or
    bad batch), rather than waiting to see if the run fully diverges.
    """
    spike = []
    for i in range (window, len(loss_history)):
        if spike_ratio * np.mean(loss_history[i - window:i]) < loss_history[i]:
            spike.append(i)
    return spike


def is_diverging(loss_history: list[float], window: int) -> bool:
    """
    `True` if the average loss over the most recent `window` steps is
    HIGHER than the average loss over the `window` steps before that
    (a sustained upward trend, not just one noisy spike). Returns
    `False` if there isn't yet enough history (fewer than `2 * window`
    steps) to compare two full windows.
    """
    if len(loss_history) < 2*window:
        return False
    if np.mean(loss_history[-window:]) > np.mean(loss_history[-2*window:-window]):
        return True
    return False
