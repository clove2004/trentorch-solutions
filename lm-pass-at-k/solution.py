import numpy as np
from typing import Any
import math

def log_comb(n, k):
    if k < 0 or k > n:
        return float('-inf')
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of P(at least one of k samples passes) from n samples with c passing."""
    if n - c < k:
        return 1.0
    return 1 - math.exp(log_comb(n - c, k) - log_comb(n, k))


def mean_pass_at_k(ns: Any, cs: Any, k: int) -> float:
    """Average pass_at_k over problems."""
    p = []
    ns = np.asarray(ns)
    cs = np.asarray(cs)
    for i in range (len(ns)):
        p.append(pass_at_k(ns[i], cs[i], k))
    return np.mean(p)
