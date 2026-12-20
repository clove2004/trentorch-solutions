def wsd_lr(step: int, peak_lr: float, warmup_steps: int, decay_start: int, total_steps: int, final_ratio: float) -> float:
    """Linear warmup, flat plateau, linear decay to peak_lr * final_ratio."""
    # TODO
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    elif step < decay_start:
        return peak_lr
    elif total_steps <= decay_start:
        return peak_lr * final_ratio
    else:
        p = min(1.0, (step - decay_start) / (total_steps - decay_start))
        return peak_lr * (1 - p * (1 - final_ratio))
