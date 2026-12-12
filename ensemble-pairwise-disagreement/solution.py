import numpy as np


def disagreement(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """
    (N01 + N10) / N for two correctness vectors of the same length.
    Raise ValueError for mismatched or empty inputs.
    """
    if len(correct_a) == 0 or len(correct_a) != len(correct_b):
        raise ValueError()
    N01, N10 = 0, 0
    for i in range (len(correct_a)):
        if correct_a[i] == 0 and correct_b[i] == 1:
            N01 += 1
        elif correct_a[i] == 1 and correct_b[i] == 0:
            N10 += 1
    return (N01 + N10)/len(correct_a)
