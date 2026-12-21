"""Review the multi-page detector's predictions without changing its decisions."""

import csv
from dataclasses import dataclass

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from src.detectors.opencv_detector import Detection
from src.ocr import Word


@dataclass
class Prediction:
    """One occurrence, including its exact detector input and unpadded OCR box."""

    page: int
    photo_x: int
    photo_y: int
    word: Word
    crop: np.ndarray
    result: Detection
    ground_truth: str = "unknown"


def load_labels(predictions, path):
    """Create a review sheet once. Match subsequent edits by location, not spelling."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["page", "photo_x", "photo_y", "ocr_text", "ground_truth"])
            for p in predictions:
                writer.writerow([p.page, p.photo_x, p.photo_y, p.word.text, "unknown"])

    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"page", "photo_x", "photo_y", "ground_truth"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected page, photo_x, photo_y and ground_truth columns in {path}")
        for row in reader:
            key = (int(row["page"]), int(row["photo_x"]), int(row["photo_y"]))
            label = (row["ground_truth"] or "").strip().lower() or "unknown"
            if label not in {"underlined", "not_underlined", "unknown"}:
                raise ValueError(f"Invalid ground_truth {label!r} for {key} in {path}")
            if key in labels:
                raise ValueError(f"Duplicate location {key} in {path}")
            labels[key] = label
    for p in predictions:
        p.ground_truth = labels.get((p.page, p.photo_x, p.photo_y), "unknown")


def write_measurements(predictions, path):
    """Print rounded values and export full precision, one row per passing component."""
    print("\nPassing components · OCR positions in photo pixels · component positions in crop pixels")
    print("Page  Text           Photo x,y    OCR W×H  ID    x   y    w   h  Area  "
          "Aspect  Coverage  cy/OCR   Fill  Label")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "page", "photo_x", "photo_y", "ocr_text", "ground_truth", "ocr_width", "ocr_height",
            "component_id", "component_x", "component_y", "component_width", "component_height",
            "pixel_area", "aspect_ratio", "horizontal_coverage", "relative_y", "fill_ratio",
        ])
        for p in predictions:
            word = p.word
            for c in p.result.components:
                if not c.is_underline:
                    continue
                aspect = c.width / c.height
                fill = c.area / (c.width * c.height)
                writer.writerow([
                    p.page, p.photo_x, p.photo_y, word.text, p.ground_truth, word.width, word.height,
                    c.component_id, c.x, c.y, c.width, c.height, c.area, aspect,
                    c.coverage, c.relative_y, fill,
                ])
                print(f"{p.page:03}   {word.text:13} ({p.photo_x:4},{p.photo_y:4}) "
                      f"{word.width:3}×{word.height:<3} "
                      f"{c.component_id:3}  {c.x:3} {c.y:3} {c.width:4} {c.height:3} "
                      f"{c.area:5} {aspect:7.2f} {c.coverage:9.3f} {c.relative_y:7.3f} "
                      f"{fill:6.3f}  {p.ground_truth}")
    print(f"Saved {path}")


def draw_components(ax, prediction):
    """Draw every component using the detector's IDs and decisions."""
    # Matplotlib centers pixels at integer coordinates. Offset boxes to their edges.
    word = prediction.word
    ax.add_patch(Rectangle(
        (-0.5, -0.5), word.width, word.height, fill=False, clip_on=False,
        edgecolor="#36d9ff", linestyle="--", linewidth=1.5,
    ))
    for c in prediction.result.components:
        color = "#54ed83" if c.is_underline else "#ffab40"
        ax.add_patch(Rectangle(
            (c.x - 0.5, c.y - 0.5), c.width, c.height, fill=False, clip_on=False,
            edgecolor=color, linewidth=1.6,
        ))
        ax.annotate(
            str(c.component_id), (c.centroid_x, c.y - 0.5), xytext=(0, 4),
            textcoords="offset points", ha="center", va="bottom", fontsize=8,
            bbox=dict(boxstyle="circle,pad=0.15", fc=color, ec="none"),
        )


def plot_page(predictions, kernel_width, path):
    """Reproduce intermediate images for display only, without reclassifying."""
    fig, axes = plt.subplots(
        len(predictions), 4, figsize=(13, 1.8 * len(predictions) + 1),
        squeeze=False, layout="constrained",
    )
    fig.suptitle(f"Page {predictions[0].page} · Green = passed · Orange = rejected · "
                 "Dashed cyan = original OCR box")
    titles = ("Grayscale", "Inverted Otsu", f"Opening {kernel_width} × 1", "Component IDs")
    for ax, title in zip(axes[0], titles):
        ax.set_title(title)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    for row, p in zip(axes, predictions):
        _, binary = cv2.threshold(p.crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        opened = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        for ax, image in zip(row, (p.crop, binary, opened, opened)):
            ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
        row[0].set_ylabel(
            f"{p.word.text}\n({p.photo_x}, {p.photo_y})\n{p.ground_truth}",
            rotation=0, ha="right", va="center", labelpad=10, parse_math=False,
        )
        draw_components(row[3], p)
    fig.savefig(path, dpi=150)
