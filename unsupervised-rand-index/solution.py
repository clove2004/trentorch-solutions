import numpy as np


def rand_index(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """
    labels_a, labels_b: 1-D cluster assignments of the same samples.

    Returns:
        fraction of sample pairs on which the two partitions agree
        (1.0 if there are fewer than two samples).
    """
    # TODO: Compare "same cluster?" for every pair under both partitions.
    a = d = 0
    n = len(labels_a)
    if n < 2:
        return 1.0
    for i in range (n):
        for j in range (i + 1, n):
            if labels_a[i] == labels_a[j] and labels_b[i] == labels_b[j]:
                a += 1
            elif labels_a[i] != labels_a[j] and labels_b[i] != labels_b[j]:
                d += 1
    return (a + d) / (n*(n - 1)/2)
