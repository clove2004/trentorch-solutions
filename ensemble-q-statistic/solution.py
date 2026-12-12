import numpy as np


def q_statistic(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """
    Kuncheva's Q for two correctness vectors. Raise ValueError for mismatched or
    empty inputs, and when the denominator N11*N00 + N01*N10 is zero.
    """
    if len(correct_a) == 0 or len(correct_a) != len(correct_b):
        raise ValueError()
    N01, N10, N11, N00 = 0, 0, 0, 0
    for i in range (len(correct_a)):
        if correct_a[i] == 0 and correct_b[i] == 1:
            N01 += 1
        elif correct_a[i] == 1 and correct_b[i] == 0:
            N10 += 1
        elif correct_a[i] == 1 and correct_b[i] == 1:
            N11 += 1
        else:
            N00 += 1
    if (N11*N00 + N01*N10) == 0:
        raise ValueError()
    return (N11*N00 - N01*N10)/(N11*N00 + N01*N10)
