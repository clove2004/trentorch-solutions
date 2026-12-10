import numpy as np


def weighted_bce_loss(p: np.ndarray, y: np.ndarray, class_weights: dict) -> float:
    """class_weights: e.g. {0: 1.0, 1: 5.0}"""
    # TODO: Same as bce_loss, but scale each sample's loss term by its
    # class weight before averaging. Clip p away from 0/1 first.
    eps = 10**(-12)
    p_safe = np.clip(p, eps, 1-eps)
    weight = np.where(y == 1, class_weights[1], class_weights[0])
    loss = -np.mean(weight*(y*np.log(p_safe) + (1 - y)*np.log(1 - p_safe)))
    return loss
