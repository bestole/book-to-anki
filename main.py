"""Run the page 58 OCR and word padding comparison."""

import cv2
import matplotlib.pyplot as plt

from src import preprocessing
from src.extraction import extract_word_image
from src.ocr import extract_words, run_ocr


image_path = "data/raw/eugenie_grandet/page_058.jpg"
overlay_path = "data/processed/page_058_boxes.png"

x_start, x_end = 190, 870
y_start, y_end = 280, 1360

# Page 58 corners from experiments/perspective.py, clockwise from top left.
use_perspective = False
page_corners = [(106, 175), (890, 163), (884, 1409), (89, 1464)]
page_width, page_height = 797, 1289

# Match exact OCR spellings, including both readings of accaparer.
target_words = {"sotte,", "torchons.", "minauderies", "açcaparer", "accaparer"}
padding_ratios = [0, 0.25, 0.5]


def prepare_page(image, use_perspective):
    """Return the grayscale OCR input and the photo-to-page transform."""
    if use_perspective:
        # Match the experiment by warping in color before grayscale conversion.
        corrected, transform = preprocessing.correct_perspective(
            image, page_corners, page_width, page_height
        )
        return preprocessing.to_grayscale(corrected), transform

    gray = preprocessing.to_grayscale(image)
    return preprocessing.crop_page(gray, x_start, x_end, y_start, y_end)


def save_overlay(page, words):
    # Draw on a separate color image to keep the OCR pixels clean.
    visualization = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    for word in words:
        cv2.rectangle(
            visualization,
            (word.x, word.y),
            (word.x + word.width - 1, word.y + word.height - 1),
            (0, 255, 0),
            1,
        )

    if not cv2.imwrite(overlay_path, visualization):
        raise OSError("Could not save visualization")
    return visualization


def show_padding_comparison(page, selected_words):
    if not selected_words:
        raise ValueError("No target words found in OCR results")

    # Keep a two-dimensional grid even for a single word or padding ratio.
    _, axes = plt.subplots(
        len(selected_words), len(padding_ratios), figsize=(12, 8), squeeze=False
    )
    for row, word in enumerate(selected_words):
        for col, ratio in enumerate(padding_ratios):
            word_image = extract_word_image(page, word, bottom_ratio=ratio)
            ax = axes[row, col]
            ax.imshow(word_image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(f"{word.text} - {ratio:.0%} padding")
            ax.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    image = preprocessing.load_image(image_path)
    page, transform = prepare_page(image, use_perspective)
    data = run_ocr(page)
    print(data.keys())
    words = extract_words(data)
    for word in words:
        print(word.text, word.x, word.y, word.width, word.height, word.confidence)

    visualization = save_overlay(page, words)
    selected_words = [word for word in words if word.text in target_words]
    show_padding_comparison(page, selected_words)

    plt.figure(figsize=(12, 16))
    plt.imshow(cv2.cvtColor(visualization, cv2.COLOR_BGR2RGB))
    plt.title("OCR Word Bounding Boxes")
    plt.tight_layout()
    plt.show()
    return words, transform


if __name__ == "__main__":
    main()
