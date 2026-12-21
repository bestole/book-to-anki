"""Compare horizontal openings on the eight reviewed page 58 word crops.

Run from the repository root with python experiments/evaluate_morphology.py.
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.evaluate_thresholding import BOTTOM_RATIO, draw_row, select_samples
from src.extraction import extract_word_image
from src.ocr import extract_words, run_ocr
from src.preprocessing import crop_page, load_image, to_grayscale


# OpenCV takes (width, height), so each rectangle spans a single pixel row.
KERNEL_SIZES = ((5, 1), (9, 1), (15, 1), (25, 1), (35, 1))


def plot_comparison(page, samples):
    fig, axes = plt.subplots(
        len(samples), 2 + len(KERNEL_SIZES), figsize=(16, 10), layout="constrained"
    )
    fig.suptitle(f"Page 58 · Horizontal opening · {BOTTOM_RATIO:.0%} bottom padding")
    axes[0, 0].set_title("Grayscale")
    axes[0, 1].set_title("Otsu (inverted)")
    for col, (width, height) in enumerate(KERNEL_SIZES, start=2):
        axes[0, col].set_title(f"Opening {width} × {height}")

    for row, word in enumerate(samples):
        crop = extract_word_image(page, word, bottom_ratio=BOTTOM_RATIO)
        _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        images = [crop, binary]
        for size in KERNEL_SIZES:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, size)
            # Erode then dilate the same Otsu input for each width. Treat pixels
            # outside the crop as black so short edge fragments cannot qualify.
            opened = cv2.morphologyEx(
                binary, cv2.MORPH_OPEN, kernel,
                borderType=cv2.BORDER_CONSTANT, borderValue=0,
            )
            images.append(opened)
        draw_row(axes[row], word, images)
    return fig


def main():
    image = load_image("data/raw/eugenie_grandet/page_058.jpg")
    page, _ = crop_page(to_grayscale(image), 190, 870, 280, 1360)
    words = extract_words(run_ocr(page))
    plot_comparison(page, select_samples(words))
    plt.show()


if __name__ == "__main__":
    main()
