"""Prepare page images and retain the mapping from photo to page coordinates."""

import cv2
import numpy as np


def load_image(path):
    """Read a color photo in OpenCV's blue, green, red channel order."""
    image = cv2.imread(path)
    if image is None:
        raise OSError("Could not load image. Check file path and format.")
    return image


def to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def crop_page(image, x_start, x_end, y_start, y_end):
    """Return a separate crop and the translation from photo to crop pixels."""
    cropped = image[y_start:y_end, x_start:x_end].copy()
    # The crop's top-left corner becomes (0, 0).
    transform = np.array([
        [1, 0, -x_start],
        [0, 1, -y_start],
        [0, 0, 1],
    ], dtype=np.float64)
    return cropped, transform


def correct_perspective(image, corners, width, height):
    """Map four clockwise photo corners, starting at top left, to a rectangle."""
    source = np.array(corners, dtype=np.float32)
    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, destination)
    corrected = cv2.warpPerspective(image, transform, (width, height))
    return corrected, transform
