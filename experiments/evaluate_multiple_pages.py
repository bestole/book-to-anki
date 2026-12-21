"""Run the frozen page 58 detector on five other photographs.

From the repository root: python experiments/evaluate_multiple_pages.py [--diagnostics]

For manual review, edit only the ground_truth column in
data/annotations/underline_labels.csv and rerun with --diagnostics.
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.detector_diagnostics import Prediction, load_labels, plot_page, write_measurements
from src.detectors.opencv_detector import detect_underline
from src.extraction import extract_word_image
from src.ocr import extract_words, run_ocr
from src.preprocessing import crop_page, load_image, to_grayscale


BOOK = Path("data/raw/eugenie_grandet")
OUTPUT = Path("data/processed/multiple_pages")
KERNEL_WIDTH = 15

# Manually selected on the original photos before running the detector.
# Each tuple is (x_start, x_end, y_start, y_end), with exclusive end coordinates.
PAGE_CROPS = {
    46: (300, 904, 463, 1345),
    47: (246, 901, 323, 1368),
    50: (214, 922, 335, 1425),
    51: (250, 993, 304, 1440),
    59: (303, 928, 378, 1370),
}


def evaluate_page(number, bounds):
    """Score every token, save the full photo overlay and retain positive crops."""
    photo = load_image(str(BOOK / f"page_{number:03}.jpg"))
    x_start, x_end, y_start, y_end = bounds
    height, width = photo.shape[:2]
    if not (0 <= x_start < x_end <= width and 0 <= y_start < y_end <= height):
        raise ValueError(f"Invalid crop for page {number}: {bounds}")

    page, _ = crop_page(to_grayscale(photo), *bounds)
    words = extract_words(run_ocr(page))
    overlay = photo.copy()
    predictions = []
    for word in words:
        crop = extract_word_image(page, word, bottom_ratio=0.50)
        # Pin the baseline settings even if the detector defaults change later.
        # The detector applies inverted Otsu and horizontal opening internally.
        result = detect_underline(
            crop, word.height, kernel_width=KERNEL_WIDTH, min_coverage=0.40, min_relative_y=0.65
        )
        if result.is_underlined:
            # Translate from page-crop coordinates back to the original photograph.
            x, y = x_start + word.x, y_start + word.y
            cv2.rectangle(
                overlay, (x, y), (x + word.width - 1, y + word.height - 1), (0, 255, 0), 2
            )
            predictions.append(Prediction(number, x, y, word, crop, result))

    path = OUTPUT / f"page_{number:03}_detector.png"
    if not cv2.imwrite(str(path), overlay):
        raise OSError(f"Could not save {path}")
    return len(words), predictions


def show_predictions(predictions):
    """Display the exact grayscale detector inputs, labeled by photo location."""
    columns = 4
    rows = max(1, (len(predictions) + columns - 1) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(13, 2.4 * rows), layout="constrained")
    fig.suptitle(f"Predicted underlines · {len(predictions)} tokens · 50% bottom padding")
    for ax in axes.flat[len(predictions):]:
        ax.axis("off")
    for ax, p in zip(axes.flat, predictions):
        ax.imshow(p.crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"Page {p.page} · {p.word.text}", parse_math=False)
        ax.set_xlabel(f"Photo position ({p.photo_x}, {p.photo_y})")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
    if not predictions:
        fig.text(0.5, 0.5, "No predicted underlines", ha="center")
    fig.savefig(OUTPUT / "predicted_crops.png", dpi=150)
    plt.show()


def main(diagnostics=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    all_predictions = []
    print("Page   OCR tokens   Predicted underlines")
    for number, bounds in PAGE_CROPS.items():
        token_count, predictions = evaluate_page(number, bounds)
        print(f"{number:03}    {token_count:10}   {len(predictions):20}")
        total_tokens += token_count
        all_predictions.extend(predictions)

    print(f"Total  {total_tokens:10}   {len(all_predictions):20}")
    for p in all_predictions:
        print(f"Page {p.page:03} at ({p.photo_x}, {p.photo_y}): {p.word.text!r}")

    if diagnostics:
        # Labels are read only after prediction, so review cannot affect detection.
        labels = Path("data/annotations/underline_labels.csv")
        load_labels(all_predictions, labels)
        write_measurements(all_predictions, OUTPUT.parent / "underline_components.csv")
        for number in PAGE_CROPS:
            group = [p for p in all_predictions if p.page == number]
            if group:
                plot_page(group, KERNEL_WIDTH, OUTPUT / f"diagnostics_{number:03}.png")
        print(f"Review {labels} using underlined, not_underlined or unknown.")

    # Show the original crop grid and any open diagnostic figures together.
    show_predictions(all_predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostics", action="store_true",
        help="Show component decisions and export measurements for manual review.",
    )
    main(diagnostics=parser.parse_args().diagnostics)
