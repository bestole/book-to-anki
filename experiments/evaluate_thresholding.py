"""Compare fixed, Otsu and adaptive thresholds on reviewed words from page 58.

Run from the repository root with python experiments/evaluate_thresholding.py.
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

# Direct script execution puts experiments/ on the import path instead of its parent.
if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.extraction import extract_word_image
from src.ocr import extract_words, run_ocr
from src.preprocessing import crop_page, load_image, to_grayscale


THRESHOLDS = (80, 120, 160, 200)
BOTTOM_RATIO = 0.5
BLOCK_SIZE = 15
C = 5

# Exact OCR tokens for the reviewed occurrences, including punctuation.
UNDERLINED = ("sotte,", "torchons.", "minauderies", "açcaparer")
UNMARKED = ("petite", "grigou", "passe", "banquier.")


def select_samples(words):
    """Require a unique match so we never silently label a different occurrence."""
    samples = []
    for token in UNDERLINED + UNMARKED:
        matches = [word for word in words if word.text == token]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one occurrence of {token!r}, found {len(matches)}. "
                "Review the page and OCR spellings before updating the samples."
            )
        samples.append(matches[0])
    return samples


def draw_row(axes, word, images):
    """Use the same intensity scale and review labels in both comparisons."""
    for ax, image in zip(axes, images):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        # Keep even an all-white result visible against the figure background.
        ax.spines[:].set_color("0.65")
        ax.spines[:].set_linewidth(0.6)

    label = "Underlined" if word.text in UNDERLINED else "Unmarked"
    axes[0].set_ylabel(
        f"{word.text}\n{label}", rotation=0, ha="right", va="center", labelpad=10
    )


def plot_comparison(page, samples):
    fig, axes = plt.subplots(
        len(samples), 1 + len(THRESHOLDS), figsize=(14, 10), layout="constrained"
    )
    fig.suptitle(f"Page 58 · Inverted binary thresholds · {BOTTOM_RATIO:.0%} bottom padding")
    axes[0, 0].set_title("Grayscale")
    for col, cutoff in enumerate(THRESHOLDS, start=1):
        axes[0, col].set_title(f"Threshold {cutoff}")

    for row, word in enumerate(samples):
        crop = extract_word_image(page, word, bottom_ratio=BOTTOM_RATIO)
        images = [crop]
        for cutoff in THRESHOLDS:
            # The first result is the cutoff used. The second is the binary image.
            # Pixels <= cutoff become white foreground (255), all others black (0).
            _, binary = cv2.threshold(crop, cutoff, 255, cv2.THRESH_BINARY_INV)
            images.append(binary)

        draw_row(axes[row], word, images)
    return fig


def plot_automatic_comparison(page, samples):
    """Compare methods and mark each crop's Otsu cutoff on its histogram."""
    titles = ("Grayscale", "Fixed 120", "Fixed 160", "Otsu", "Adaptive mean", "Adaptive Gaussian")
    fig, axes = plt.subplots(len(samples), len(titles), figsize=(15, 11), layout="constrained")
    fig.suptitle(
        f"Page 58 · {BOTTOM_RATIO:.0%} bottom padding · Adaptive window "
        f"{BLOCK_SIZE} × {BLOCK_SIZE}, C = {C}"
    )
    for ax, title in zip(axes[0], titles):
        ax.set_title(title)

    hist, panels = plt.subplots(4, 2, figsize=(11, 9), sharex=True, layout="constrained")
    hist.suptitle("Page 58 · Grayscale intensity distributions")
    hist.supxlabel("Pixel intensity (0 = black, 255 = white)")
    hist.supylabel("Pixel count")

    for row, word in enumerate(samples):
        crop = extract_word_image(page, word, bottom_ratio=BOTTOM_RATIO)
        _, fixed_120 = cv2.threshold(crop, 120, 255, cv2.THRESH_BINARY_INV)
        _, fixed_160 = cv2.threshold(crop, 160, 255, cv2.THRESH_BINARY_INV)
        # Otsu selects the cutoff from this crop, ignoring the supplied zero.
        cutoff, otsu = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

        # Each pixel gets its own local cutoff: neighborhood average minus C.
        mean = cv2.adaptiveThreshold(
            crop, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, BLOCK_SIZE, C
        )
        gaussian = cv2.adaptiveThreshold(
            crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, BLOCK_SIZE, C
        )
        draw_row(axes[row], word, [crop, fixed_120, fixed_160, otsu, mean, gaussian])
        axes[row, 3].set_xlabel(f"Cutoff {cutoff:.0f}", labelpad=1)

        # Flatten the grayscale pixels and center one bin on each integer intensity.
        ax = panels.flat[row]
        ax.hist(crop.ravel(), bins=256, range=(-0.5, 255.5), histtype="stepfilled", color="#356789")
        ax.axvline(cutoff, color="#bc4318", linestyle="--", label=f"Otsu {cutoff:.0f}")
        ax.set_title(word.text)
        ax.set_xlim(-0.5, 255.5)
        ax.set_xticks([0, 50, 100, 150, 200, 255])
        ax.legend(loc="upper left", frameon=False)
    return fig, hist


def main():
    image = load_image("data/raw/eugenie_grandet/page_058.jpg")
    page, _ = crop_page(to_grayscale(image), 190, 870, 280, 1360)
    # OCR runs once so all columns compare the same pixels and word boxes.
    words = extract_words(run_ocr(page))
    samples = select_samples(words)
    plot_comparison(page, samples)
    plot_automatic_comparison(page, samples)
    plt.show()


if __name__ == "__main__":
    main()
