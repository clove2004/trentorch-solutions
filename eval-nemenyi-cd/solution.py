import math


def nemenyi_cd(k: int, n: int, q_alpha: float) -> float:
    """
    Critical difference q_alpha * sqrt(k (k + 1) / (6 n)).
    Raise ValueError for k < 2, n < 1, or q_alpha <= 0.
    """
    if k < 2 or n < 1 or q_alpha <= 0:
        raise ValueError()
    return q_alpha * math.sqrt(k*(k + 1)/(6*n))


def significantly_different(rank_a: float, rank_b: float, cd: float) -> bool:
    """
    True when |rank_a - rank_b| >= cd. Raise ValueError for negative cd.
    """
    if cd < 0 :
        raise ValueError()
    return abs(rank_a - rank_b) >= cd
