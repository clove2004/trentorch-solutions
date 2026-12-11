import numpy as np


def gain_ratio(feature: np.ndarray, labels: np.ndarray) -> float:
    """
    feature: 1-D array, one categorical value per sample.
    labels: 1-D array of class labels, same length as feature.

    Returns:
        information gain of splitting on `feature`, divided by the
        split's intrinsic value (base-2 logs). 0.0 if the input is
        empty or the feature has only one distinct value.
    """
    # TODO: Implement gain ratio from Theory.
    def entropy(labels_e):
        unique_vals, counts = np.unique(labels_e, return_counts=True)
        p_c = counts/len(labels_e)
        return -np.sum(p_c * np.log2(p_c))
    unique_val_feature, counts = np.unique(feature, return_counts=True)
    gain = entropy(labels)
    n = len(labels)
    if len(unique_val_feature) < 2 or n == 0:
        return 0.0
    for val in unique_val_feature:
        label_val = labels[feature == val]
        gain -= entropy(label_val) * (len(label_val)/n)
    p_f = counts/n
    IF = -np.sum(p_f*np.log2(p_f))
    return gain/IF
