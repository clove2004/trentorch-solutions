import numpy as np
from typing import Any
from numpy.typing import ArrayLike


def choice_scores(logprobs: ArrayLike, lengths: ArrayLike, mode: str = "sum") -> np.ndarray:
    """'sum' returns logprobs, 'mean' returns logprobs / lengths, otherwise ValueError."""
    logprobs = np.asarray(logprobs)
    lengths = np.asarray(lengths)
    if mode == "sum":
        return logprobs
    elif mode == "mean":
        return logprobs / lengths
    else:
        raise ValueError()


def pick_choice(logprobs: ArrayLike, lengths: ArrayLike, mode: str = "sum") -> int:
    """Index of the best-scoring candidate (lowest index on ties)."""
    scores = choice_scores(logprobs, lengths, mode)
    return np.argmax(scores)


def multiple_choice_accuracy(all_logprobs: list[Any], all_lengths: list[Any], labels: list[int], mode: str = "sum") -> float:
    """Fraction of questions whose picked index equals the label."""
    check = []
    for i in range (len(all_logprobs)):
        idx = pick_choice(all_logprobs[i], all_lengths[i], mode)
        if idx == labels[i]:
            check.append(1)
        else:
            check.append(0)
    return np.mean(check)
