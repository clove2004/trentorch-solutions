import numpy as np


class ArrayDataset:
    """
    The simplest possible Dataset: wraps two parallel NumPy arrays
    (features and targets) and exposes them index-by-index, matching
    PyTorch's Dataset contract: `__len__` and `__getitem__`.
    """

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = features
        self.targets = targets

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx], self.targets[idx]


class DataLoader:
    """
    Wraps a Dataset (anything supporting __len__ and __getitem__) and
    iterates over it in BATCHES, optionally shuffling the order once per
    full pass (once per `for batch in loader:` loop), using `seed` for
    reproducibility.
    """

    def __init__(self, dataset, batch_size: int, shuffle: bool = False, seed: int | None = None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        """
        Yields (batch_features, batch_targets) pairs, each a stacked
        NumPy array of up to `batch_size` samples, until every sample in
        the dataset has been yielded exactly once (the LAST batch may be
        smaller than batch_size if the dataset size doesn't divide evenly).
        """
        indices = [i for i in range (self.dataset.__len__())]
        if self.shuffle:
            rng = np.random.RandomState(self.seed)
            rng.shuffle(indices)
        n = self.dataset.__len__()
        for start in range (0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            yield self.dataset.__getitem__(indices[start:end])
            

    def __len__(self) -> int:
        """The number of batches one full pass produces."""
        n = self.dataset.__len__()
        return (n + self.batch_size - 1) // self.batch_size
