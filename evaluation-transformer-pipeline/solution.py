import numpy as np


class MinMaxScaler:
    """
    Scales each column to [0, 1] using the training minimum and maximum.
    A column with zero training range maps every value to 0.
    """

    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        self.min_x = np.min(X, axis=0)
        self.max_x = np.max(X, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        mauso = self.max_x - self.min_x
        mauso_save = np.where(mauso == 0, 1.0, mauso)
        ans = (X - self.min_x)/mauso_save
        ans = np.where(mauso == 0, 0.0, ans)
        return ans

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class Pipeline:
    """
    Runs a list of transformers in order. fit_transform fits each step
    on the output of the previous one. transform replays the fitted steps.
    """

    def __init__(self, steps: list) -> None:
        self.steps = list(steps)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X_cur = X.copy()
        for step in self.steps:
            X_cur = step.fit_transform(X_cur)
        return X_cur

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_cur = X.copy()
        for step in self.steps:
            X_cur = step.transform(X_cur)
        return X_cur
