def bytes_per_param(zero_stage: int, n_gpus: int) -> float:
    """Bytes per parameter on one GPU: weights 2, grads 2, optimizer 12, sharded by ZeRO stage."""
    # TODO
    if zero_stage == 0:
        return 2 + 2 + 12
    elif zero_stage == 1:
        return 2 + 2 + 12/n_gpus
    elif zero_stage == 2:
        return 2 + 2/n_gpus + 12/n_gpus
    elif zero_stage == 3:
        return 2/n_gpus + 2/n_gpus + 12/n_gpus
    else:
        raise ValueError()


def training_memory_gib(n_params: float, zero_stage: int, n_gpus: int) -> float:
    """Per-GPU memory in GiB for parameters, gradients and optimizer state."""
    # TODO
    return n_params * bytes_per_param(zero_stage, n_gpus) / (2 ** 30)
