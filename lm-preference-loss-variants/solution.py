import numpy as np
from numpy.typing import ArrayLike


def ipo_loss(pi_chosen: ArrayLike, pi_rejected: ArrayLike, ref_chosen: ArrayLike, ref_rejected: ArrayLike, tau: float) -> float:
    """Mean (h - 1/(2 tau))**2 with h the log-ratio difference."""
    pi_chosen = np.asarray(pi_chosen, dtype=float)
    pi_rejected = np.asarray(pi_rejected, dtype=float)
    ref_chosen = np.asarray(ref_chosen, dtype=float)
    ref_rejected = np.asarray(ref_rejected, dtype=float)

    h = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)
    return float(np.mean((h - 1.0 / (2.0 * tau)) ** 2))


def simpo_loss(pi_chosen: ArrayLike, pi_rejected: ArrayLike, len_chosen: ArrayLike, len_rejected: ArrayLike, beta: float, gamma: float) -> float:
    """Reference-free, length-normalised loss with a target margin gamma."""
    pi_chosen = np.asarray(pi_chosen, dtype=float)
    pi_rejected = np.asarray(pi_rejected, dtype=float)
    len_chosen = np.asarray(len_chosen, dtype=float)
    len_rejected = np.asarray(len_rejected, dtype=float)

    z = beta * (pi_chosen / len_chosen - pi_rejected / len_rejected) - gamma
    return float(np.mean(np.logaddexp(0.0, -z)))
