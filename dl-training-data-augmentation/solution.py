import numpy as np


def horizontal_flip(image: np.ndarray) -> np.ndarray:
    """
    Flips `image` (shape (H, W, ...)) left-to-right along its WIDTH axis
    (axis 1). A photo of a dog mirrored left-to-right is still, obviously,
    a photo of the same dog, this is exactly what "label-preserving"
    means: the transformation changes the pixels but not the correct
    label.
    """
    return np.flip(image, axis=1).copy()


def random_crop(image: np.ndarray, crop_h: int, crop_w: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Crops a (crop_h, crop_w) region out of `image` (shape (H, W, ...)) at
    a RANDOM valid position (chosen using `rng`, so results are
    reproducible given the same rng state), and returns just that region.
    """
    H, W = image.shape[0], image.shape[1]
    max_top = H - crop_h
    max_left = W - crop_w
    top = rng.randint(0, max_top + 1)
    left = rng.randint(0, max_left + 1)
    return image[top : top + crop_h, left :  left + crop_w].copy()


def add_gaussian_noise(image: np.ndarray, std: float, rng: np.random.RandomState) -> np.ndarray:
    """
    Adds independent Gaussian noise (mean 0, standard deviation `std`) to
    every pixel of `image`, generated via `rng`.
    """
    noise = rng.normal(0.0, std, size=image.shape)
    return image + noise
