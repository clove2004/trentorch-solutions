import numpy as np


def isoflop_optimum(params, losses) -> float:
    """Minimum of a quadratic fit of loss against ln(params); returns the optimal parameter count."""
    # TODO
    params = np.asarray(params)
    losses = np.asarray(losses)
    x = np.log(params)
    a, b, c = np.polyfit(x, losses, 2)
    if a <= 0:
        raise ValueError()
    return np.exp(-b / (2*a))


def fit_power_law(x, y):
    """Fit y = a * x**b by least squares in log space; returns (a, b)."""
    # TODO
    x = np.asarray(x)
    y = np.asarray(y)
    b, c = np.polyfit(np.log(x), np.log(y), 1)
    return np.exp(c), b
