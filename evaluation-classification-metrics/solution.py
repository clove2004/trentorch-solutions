import numpy as np


def precision_recall_f1(
    labels: np.ndarray, predictions: np.ndarray
) -> tuple[float, float, float]:
    """
    labels, predictions: {0, 1}-valued, same shape.

    Returns:
        (precision, recall, f1). Each is 0.0 if its denominator would
        be 0 (no positive predictions for precision, no actual
        positives for recall).
    """
    # TODO: true_positives  = predicted 1 AND actually 1
    #       false_positives = predicted 1 AND actually 0
    #       false_negatives = predicted 0 AND actually 1
    # precision = tp / (tp + fp), recall = tp / (tp + fn)
    # f1 = 2 * precision * recall / (precision + recall)
    tp = fp = fn = 0
    n = len(labels)
    for i in range (n):
        if predictions[i] == 1 and labels[i] == 1:
            tp += 1
        elif predictions[i] == 1 and labels[i] == 0:
            fp += 1
        elif predictions[i] == 0 and labels[i] == 1:
            fn += 1
    
    precision = tp/(tp + fp) if (tp + fp) != 0 else 0
    recall = tp/(tp + fn) if (tp + fn) != 0 else 0
    f1 = 2*precision*recall/(precision + recall) if (precision + recall) else 0
    return precision, recall, f1


def roc_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    labels: {0, 1}-valued.
    scores: a continuous score (e.g. a predicted probability), higher
    means "more likely class 1."

    Returns:
        (fpr, tpr, thresholds), one entry per threshold tried:
        every distinct score value, from highest to lowest, plus
        +infinity (the threshold that classifies everything as 0).
        fpr[i]/tpr[i] are the false/true positive rate when predicting
        1 for every score >= thresholds[i].
    """
    # TODO: thresholds = [inf] followed by every unique score, sorted
    # descending. For each threshold, predictions = (scores >=
    # threshold), then the same tp/fp counting as precision_recall_f1,
    # divided by the TOTAL number of actual positives/negatives (not
    # predicted) to get tpr/fpr.
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    P = np.sum(labels == 1)
    N = np.sum(labels == 0)

    unique_scores = np.unique(scores)[::-1]
    thresholds = np.concatenate(([np.inf], unique_scores))

    fpr_list = []
    tpr_list = []
    for t in thresholds:
        preds = scores >= t
        tp = np.sum((labels == 1) & (preds == 1))
        fp = np.sum((labels == 0) & (preds == 1))
        tpr_list.append(tp/P if P != 0 else 0)
        fpr_list.append(fp/N if N != 0 else 0)
    return np.asarray(fpr_list), np.asarray(tpr_list), thresholds

def auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Area under the ROC curve, via the trapezoidal rule."""
    # TODO: Sort by fpr first (roc_curve's own order is descending by
    # threshold, not ascending by fpr), then np.trapezoid. Use a stable sort:
    # many points share the same fpr, and their order changes the area.
    n = len(fpr)
    ans = 0
    for i in range (1, n):
        ans += 0.5*(tpr[i] + tpr[i - 1])*(fpr[i] - fpr[i - 1])
    return ans
