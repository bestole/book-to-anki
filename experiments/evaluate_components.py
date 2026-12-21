"""Measure every foreground component on the reviewed page 58 crops.

Run from the repository root with python experiments/evaluate_components.py.
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_thresholding import BOTTOM_RATIO, draw_row, select_samples
from src.extraction import extract_word_image
from src.ocr import extract_words, run_ocr
from src.preprocessing import crop_page, load_image, to_grayscale


def open_crop(crop):
    """Match the 15 × 1 column in evaluate_morphology, including black borders."""
    _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    return cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )


def measure_components(opened, word):
    """Return one record per connected group, in crop-local pixel coordinates."""
    count, _, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    components = []
    # ID 0 is the black background. Keep every other ID, including tiny fragments.
    for component_id in range(1, count):
        x, y, width, height, area = stats[component_id]
        cx, cy = centroids[component_id]
        # Only the bottom is padded, so the two height measurements share an origin.
        components.append({
            "ID": component_id,
            "x": x, "y": y, "w": width, "h": height, "area": area,
            "cx": cx, "cy": cy,
            "aspect": width / height,
            "coverage": width / word.width,
            "cy/OCR": cy / word.height,
            "cy/crop": cy / opened.shape[0],
            "fill": area / (width * height),
        })
    return components


def print_table(word, crop, components):
    print(f"\n{word.text}   OCR {word.width} × {word.height} px   "
          f"crop {crop.shape[1]} × {crop.shape[0]} px")
    if not components:
        print("No foreground components")
        return
    print(" ID   x   y   w   h  area      cx      cy  aspect  coverage  cy/OCR  cy/crop    fill")
    for c in components:
        print(f"{c['ID']:3} {c['x']:3} {c['y']:3} {c['w']:3} {c['h']:3} {c['area']:5} "
              f"{c['cx']:7.2f} {c['cy']:7.2f} {c['aspect']:7.2f} {c['coverage']:9.3f} "
              f"{c['cy/OCR']:7.3f} {c['cy/crop']:8.3f} {c['fill']:7.3f}")


def draw_boxes(ax, word, components):
    # Matplotlib places pixel centers at integer coordinates. Draw along the edges.
    ax.add_patch(Rectangle(
        (-0.5, -0.5), word.width, word.height, fill=False,
        edgecolor="#00e1ff", linestyle="--", linewidth=1.6, clip_on=False,
    ))
    for c in components:
        ax.add_patch(Rectangle(
            (c["x"] - 0.5, c["y"] - 0.5), c["w"], c["h"],
            fill=False, edgecolor="#ff9e22", linewidth=1.4, clip_on=False,
        ))
        # Place the number beside the box on the side with more space.
        left = c["x"] > word.width - c["x"] - c["w"]
        edge = c["x"] if left else c["x"] + c["w"]
        ax.annotate(
            str(c["ID"]), (edge - 0.5, c["cy"]), xytext=(-8 if left else 8, 0),
            textcoords="offset points", ha="center", va="center", fontsize=8,
            color="black", bbox=dict(boxstyle="circle,pad=0.15", fc="#ff9e22", ec="none"),
        )


def main():
    image = load_image("data/raw/eugenie_grandet/page_058.jpg")
    page, _ = crop_page(to_grayscale(image), 190, 870, 280, 1360)
    samples = select_samples(extract_words(run_ocr(page)))
    fig, axes = plt.subplots(len(samples), 3, figsize=(12, 12), layout="constrained")
    fig.suptitle("Page 58 · Dashed cyan = OCR box · Orange = component ID")
    for ax, title in zip(axes[0], ("Grayscale", "Otsu + 15 × 1 opening", "Component boxes")):
        ax.set_title(title)

    for row, word in enumerate(samples):
        crop = extract_word_image(page, word, bottom_ratio=BOTTOM_RATIO)
        opened = open_crop(crop)
        components = measure_components(opened, word)
        print_table(word, crop, components)
        draw_row(axes[row], word, [crop, opened, opened])
        draw_boxes(axes[row, 2], word, components)
    plt.show()


if __name__ == "__main__":
    main()
