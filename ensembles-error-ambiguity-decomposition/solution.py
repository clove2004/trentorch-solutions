import numpy as np


def ambiguity_decomposition(predictions: np.ndarray, target: np.ndarray) -> tuple:
    """
    predictions: (n_models, n_samples) regressor outputs.
    target: (n_samples,) true values.

    Returns:
        (ensemble_error, mean_individual_error, ambiguity), all mean
        squared quantities, for the simple-average ensemble.
    """
    # TODO: Compute the three quantities from their definitions.
    H = np.mean(predictions, axis=0)
    ensemble_error = float(np.mean((H - target)**2))
    mean_individual_error = float(np.mean(np.mean((predictions - target) ** 2, axis=1)))
    ambiguity = float(np.mean(np.mean((predictions - H) ** 2, axis=1)))
    return ensemble_error, mean_individual_error, ambiguity
