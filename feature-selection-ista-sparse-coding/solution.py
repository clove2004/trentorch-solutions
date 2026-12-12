import numpy as np


def soft_threshold(z: np.ndarray, t: float) -> np.ndarray:
    """Elementwise soft threshold: sign(z) * max(|z| - t, 0)."""
    return np.sign(z) * np.maximum(np.abs(z) - t, 0)


def sparse_code(D: np.ndarray, y: np.ndarray, lam: float = 0.1, iters: int = 100) -> np.ndarray:
    """
    ISTA for min 0.5 * ||y - D x||^2 + lam * ||x||_1, starting from x = 0.
    Step size is 1 / ||D||_2^2 (or 1.0 if that is zero). Raises ValueError for
    shape mismatch, negative lam, or negative iters.
    """
    if D.ndim != 2 or D.shape[0] != len(y):
        raise ValueError()
    if lam < 0 or iters < 0:
        raise ValueError()
        
    n, d = D.shape
    x = np.zeros(d)
    L = np.linalg.norm(D, 2)**2
    if L == 0:
        step = 1.0
    else:
        step = 1.0 / L
        
    for _ in range(iters):
        g = D.T @ (D @ x - y)
        x = soft_threshold(x - step * g, step * lam)
        
    return x
