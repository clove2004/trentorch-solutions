import numpy as np


def one_hot_fit(values) -> list:
    """
    Sorted list of the distinct values in values. This list fixes the
    column order for one_hot_transform.
    """
    return list(sorted(set(values)))


def one_hot_transform(values, categories) -> np.ndarray:
    """
    Float matrix of shape (len(values), len(categories)). Column j is 1
    where the value equals categories[j]. Raises ValueError for any
    value not in categories.
    """
    for val in values:
        if val not in categories:
            raise ValueError()
    ans = np.zeros((len(values), len(categories)), dtype=float)
    for i in range (len(values)):
        id = None
        for j in range (len(categories)):
            if values[i] == categories[j]:
                id = j
                break 
        if id is None:
            raise ValueError()
        ans[i][j] = 1
    return ans
