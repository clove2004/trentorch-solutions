import numpy as np


def stratified_train_test_split(
    y: np.ndarray, test_fraction: float = 0.25, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split indices so each class keeps its proportion on both sides.
    For each class, round(test_fraction * class_count) members go to the
    test set, chosen with a generator seeded by seed. Returns
    (train_indices, test_indices), both sorted. Raises ValueError when
    test_fraction is outside [0, 1].
    """
    if not (0 <= test_fraction <= 1):
        raise ValueError()
    y = np.asarray(y)
    train_indices = []
    test_indices = []
    unique_val = np.unique(y)
    rng = np.random.default_rng(seed)
    for val in unique_val:
        indices = np.where(y == val)[0]
        n_c = len(indices)
        rng.shuffle(indices)
        n_test = round(test_fraction * n_c)
        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])
    train_indices.sort()
    test_indices.sort()
    
    return np.asarray(train_indices), np.asarray(test_indices)
