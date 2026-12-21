"""Run the baseline on every page 58 OCR token. Run from the repository root."""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors.opencv_detector import detect_underline
from src.extraction import extract_word_image
from src.ocr import extract_words, run_ocr
from src.preprocessing import crop_page, load_image, to_grayscale


# One point inside each reviewed word, relative to the manual page crop.
# These names are for reporting only. Matching uses unpadded OCR boxes.
REFERENCES = {
    "sotte": (260, 741),
    "torchons": (80, 806),
    "minauderies": (97, 914),
    "accaparer": (80, 986),
}
X_START, Y_START = 190, 280
OUTPUT = Path("data/processed")


def predict_words(page, words):
    """Keep positive occurrences in reading order, including their exact inputs."""
    predictions = []
    for word in words:
        crop = extract_word_image(page, word, bottom_ratio=0.5)
        result = detect_underline(crop, word.height)
        if result.is_underlined:
            predictions.append((word, crop, result))
    return predictions


def report(predictions):
    """Print component geometry and match each reference at most once."""
    unmatched = REFERENCES.copy()
    print("Word boxes are page-crop relative. Component coordinates are word-crop relative.")
    for word, _, result in predictions:
        reference = "unmatched"
        for name, (x, y) in unmatched.items():
            if (word.x <= x < word.x + word.width and
                    word.y <= y < word.y + word.height):
                reference = name
                break
        unmatched.pop(reference, None)
        print(f"\n{word.text!r}  OCR box (x,y,w,h) = "
              f"({word.x},{word.y},{word.width},{word.height})  reference = {reference}")
        print(" ID   x   y   w   h  area      cx      cy  coverage  cy/OCR  passes")
        for c in result.components:
            print(f"{c.component_id:3} {c.x:3} {c.y:3} {c.width:3} {c.height:3} "
                  f"{c.area:5} {c.centroid_x:7.2f} {c.centroid_y:7.2f} "
                  f"{c.coverage:9.3f} {c.relative_y:7.3f}  {c.is_underline}")

    matched = len(REFERENCES) - len(unmatched)
    print(f"\nReviewed locations found: {matched}/{len(REFERENCES)}")
    print("Missed locations:", ", ".join(unmatched) or "none")
    print("Unmatched predictions:", len(predictions) - matched)


def visualize(photo, predictions):
    """Draw on a copy of the full photo and save a separate grayscale crop grid."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    overlay = photo.copy()
    for word, _, _ in predictions:
        # Undo the manual crop translation to draw in original photo coordinates.
        x, y = X_START + word.x, Y_START + word.y
        cv2.rectangle(overlay, (x, y), (x + word.width - 1, y + word.height - 1),
                      (0, 255, 0), 2)
    if not cv2.imwrite(str(OUTPUT / "page_058_detector.png"), overlay):
        raise OSError("Could not save the detector overlay")

    fig, ax = plt.subplots(figsize=(9, 12), layout="constrained")
    ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    ax.set_title(f"Page 58 · {len(predictions)} predicted underlines")
    ax.axis("off")

    rows = max(1, (len(predictions) + 1) // 2)
    grid, axes = plt.subplots(rows, 2, figsize=(10, 2.5 * rows), layout="constrained")
    grid.suptitle("Predicted underlines · 50% bottom padding" if predictions else "No predictions")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (word, crop, _) in zip(axes.flat, predictions):
        ax.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"{word.text}  ({word.x}, {word.y})", parse_math=False)
    grid.savefig(OUTPUT / "page_058_detector_crops.png", dpi=150)
    plt.show()


def main():
    photo = load_image("data/raw/eugenie_grandet/page_058.jpg")
    page, _ = crop_page(to_grayscale(photo), X_START, 870, Y_START, 1360)
    words = extract_words(run_ocr(page))
    predictions = predict_words(page, words)
    print("Total OCR tokens:", len(words))
    print("Predicted underlined words:", len(predictions))
    report(predictions)
    visualize(photo, predictions)


if __name__ == "__main__":
    main()
