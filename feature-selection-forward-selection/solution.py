import numpy as np


def forward_selection(X: np.ndarray, y: np.ndarray, k: int) -> list:
    """
    Greedily pick k columns of X, each step adding the column that maximizes
    the in-sample R^2 of an OLS fit with an intercept. Returns the indices in
    pick order. Raises ValueError if k is outside 1..d.
    """
    n_samples, d = X.shape
    if not (1 <= k <= d):
        raise ValueError()
    def calc_r2(X_subset, y):
        ones = np.ones((X_subset.shape[0], 1), dtype=X_subset.dtype)
        X_start = np.hstack((ones, X_subset))
        w = np.linalg.lstsq(X_start, y, rcond=None)[0]
        y_pred = X_start @ w
        SS_res = np.sum((y - y_pred)**2)
        SS_tot = np.sum((y - np.mean(y))**2)
        if SS_tot == 0:
            return 0.0
        return 1 - (SS_res / SS_tot)
    
    selected_features = [] 
    remaining_features = list(range(d))
    for _ in range (k):
        best_fea, best_r2 = -1, -float('inf')
        for fea in remaining_features:
            new_subset = selected_features + [fea]
            r2 = calc_r2(X[:, new_subset], y)
            if r2 > best_r2:
                best_fea = fea
                best_r2 = r2
        selected_features.append(best_fea)
        remaining_features.remove(best_fea)
    return selected_features
