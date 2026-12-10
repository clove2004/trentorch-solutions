import numpy as np


def gaussian_elimination_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Solves the square linear system a @ x = b via Gaussian elimination
    WITH PARTIAL PIVOTING -- no np.linalg.inv/solve/pinv anywhere in
    here, this function IS the solver those hide.

    At each column, swap in the row (at or below the current one) with
    the largest-magnitude entry in that column before eliminating, then
    back-substitute once the matrix is upper-triangular.

    a: shape (n, n), guaranteed invertible.
    b: shape (n,).
    Returns x, shape (n,), solving a @ x == b.
    """
    A = np.array(a, dtype=float)
    b = np.array(b, dtype=float).reshape(-1, 1)
    n = A.shape[0]
    M = np.hstack([A, b])
    tol = float(1e-10)
    for row in range (n):
        cur_r = row + np.argmax(np.abs(M[row:, row]))
        if np.abs(M[cur_r][row]) <= tol:
            return None 
        M[[row, cur_r]] = M[[cur_r, row]]
        for i in range (row + 1, n):
            fac = M[i][row]/M[row][row]
            M[i, row:] -= fac*M[row, row:]
    
    x = np.zeros(n, dtype = float)
    for i in range (n - 1, -1, -1):
        su = np.dot(M[i, i + 1:n], x[i + 1:n])
        x[i] = (M[i][n] - su)/M[i][i]

    return x


def ridge_regression_predict(
    input: np.ndarray, target: np.ndarray, lam: float, queries: np.ndarray
) -> np.ndarray:
    """
    Fits ridge regression via the closed-form normal equation, solved
    with your own gaussian_elimination_solve above (never
    np.linalg.inv/solve/pinv), then predicts for every row of `queries`.

    Convention (deliberately different from `Ridge Regression (L2)`):
    the bias column is appended as the LAST column of the augmented
    design matrix, and regularization applies to every dimension of the
    normal equation, including the bias -- no zeroing the last
    diagonal entry.

    input: shape (n, d) training features.
    target: shape (n,) training targets.
    lam: non-negative L2 regularization strength.
    queries: shape (m, d) feature rows to predict for.
    Returns predictions, shape (m,).
    """
    X = np.column_stack((input, np.ones(input.shape[0])))
    X_queries = np.column_stack((queries, np.ones(queries.shape[0])))
    I = np.eye(input.shape[1] + 1)
    y = target.reshape(-1, 1)
    A = X.T @ X  + lam*I
    b = X.T @ y
    w = gaussian_elimination_solve(A, b)
    pred = X_queries @ w
    return pred
