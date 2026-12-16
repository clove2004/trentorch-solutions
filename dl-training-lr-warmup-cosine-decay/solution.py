import numpy as np


def linear_warmup_lr(step: int, warmup_steps: int, base_lr: float) -> float:
    """
    Ramps the learning rate linearly from 0 up to base_lr over the
    first `warmup_steps` steps, then holds at base_lr afterward.
    """
    if step == 0:
        return 0.0
    elif step >= warmup_steps:
        return base_lr
    return float(base_lr * (step / warmup_steps))


def cosine_decay_lr(step: int, total_steps: int, base_lr: float, min_lr: float = 0.0) -> float:
    """
    Decays the learning rate smoothly from base_lr down to min_lr,
    following one half-period of a cosine curve, reaching min_lr
    exactly at `total_steps` and staying there afterward.

        progress = min(1, step / total_steps)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * progress))
    """
    if step == 0:
        return base_lr
    elif step >= total_steps:
        return min_lr
    progress = min(1, step / total_steps)
    lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))
    return float(lr)


def warmup_cosine_lr(
    step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float = 0.0
) -> float:
    """
    Combines both schedules: linear_warmup_lr for the first
    `warmup_steps` steps (already provided above), then cosine_decay_lr
    (also provided above) for the remaining steps, re-based so the
    decay phase itself starts counting from 0 at the moment warmup ends.
    """
    if step < warmup_steps:
        return linear_warmup_lr(step, warmup_steps, base_lr)
    else:
        return cosine_decay_lr(step - warmup_steps, total_steps - warmup_steps, base_lr, min_lr)
