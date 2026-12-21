"""Detect horizontal strokes using only grayscale pixels and the unpadded height."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Component:
    """Geometry in crop pixels, plus the two normalized features and decision."""

    component_id: int
    x: int
    y: int
    width: int
    height: int
    area: int
    centroid_x: float
    centroid_y: float
    coverage: float
    relative_y: float
    is_underline: bool


@dataclass
class Detection:
    is_underlined: bool
    components: list[Component]


def detect_underline(
    crop: np.ndarray,
    ocr_height: int,
    *,
    kernel_width: int = 15,
    min_coverage: float = 0.40,
    min_relative_y: float = 0.65,
) -> Detection:
    """Expect a grayscale word with padding only below its original OCR box."""
    if crop.ndim != 2 or crop.size == 0 or crop.dtype != np.uint8:
        raise ValueError("Expected a nonempty 8-bit grayscale crop")
    if not 0 < ocr_height <= crop.shape[0]:
        raise ValueError("OCR height must be positive and fit inside the crop")
    if kernel_width < 1:
        raise ValueError("Kernel width must be positive")

    _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    opened = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    count, _, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)

    components = []
    for component_id in range(1, count):  # Skip background ID 0.
        x, y, width, height, area = map(int, stats[component_id])
        cx, cy = map(float, centroids[component_id])
        coverage = width / crop.shape[1]
        relative_y = cy / ocr_height  # Can exceed 1 inside the bottom padding.
        components.append(Component(
            component_id=component_id, x=x, y=y, width=width, height=height,
            area=area, centroid_x=cx, centroid_y=cy,
            coverage=coverage, relative_y=relative_y,
            is_underline=coverage >= min_coverage and relative_y >= min_relative_y,
        ))

    return Detection(
        is_underlined=any(c.is_underline for c in components),
        components=components,
    )
