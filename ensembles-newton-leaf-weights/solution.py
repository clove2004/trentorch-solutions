import numpy as np


def logistic_grad_hess(y: np.ndarray, raw: np.ndarray):
    """
    Gradient and Hessian of logistic loss at raw scores. Returns (g, h).
    Raises ValueError when y has values other than 0 and 1.
    """
    p = 1/(1 + np.exp(raw))
    unique_vals = np.unique(y)
    if len(unique_vals) > 2 or unique_vals[0] < 0 or unique_vals[-1] > 1:
        raise ValueError()
    g = p - y
    h = p*(1 - p)
    return g, h

def leaf_weight(G: float, H: float, lam: float) -> float:
    """
    Optimal leaf value -G / (H + lam). Raises ValueError when lam <= 0.
    """
    if lam <= 0:
        raise ValueError()
    if (H + lam) == 0:
        return 0.0
    return -G/(H + lam)


def split_gain(G_L: float, H_L: float, G_R: float, H_R: float, lam: float, gamma: float) -> float:
    """
    Second-order split gain minus gamma. Raises ValueError when lam <= 0.
    """
    if lam <= 0:
        raise ValueError()
    G = G_L + G_R
    H = H_L + H_R
    return 0.5*(G_L*G_L/(H_L + lam) +  G_R*G_R/(H_R + lam) - G*G/(H + lam)) - gamma
