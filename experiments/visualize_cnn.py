"""Run from the repository root with python -m experiments.visualize_cnn IMAGE."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
from matplotlib import colormaps, get_data_path
from PIL import Image, ImageDraw, ImageFont

from src import preprocessing
from src.detectors.cnn_detector import load_model, load_page, predict

OUTPUT = Path("data/processed/cnn_eval")


def timed_prediction(page, model, plan):
    """Warm up once, then time only the CPU detector, including padding and stitching."""
    predict(page, model, plan)
    times = []
    for _ in range(3):
        start = perf_counter()
        result = predict(page, model, plan)
        times.append((perf_counter() - start) * 1000)
    return result, median(times)


def evaluate(page, model):
    """Visualize the default tiled prediction and compare with the same input in one pass."""
    tiled, tiled_ms = timed_prediction(page, model, "fixed128")
    whole, whole_ms = timed_prediction(page, model, "page")
    mask = tiled.mask
    # OpenCV counts the background as label zero. Keep all foreground components.
    labels, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    metrics = {
        "width": page.shape[1],
        "height": page.shape[0],
        "fixed128_median_ms": tiled_ms,
        "page_median_ms": whole_ms,
        "predicted_pixels": int(mask.sum()),
        "components_8_connected": labels - 1,
        "min_logit": float(tiled.logits.min()),
        "max_logit": float(tiled.logits.max()),
        "different_mask_pixels": int(np.count_nonzero(mask != whole.mask)),
        "max_abs_logit_difference": float(np.abs(tiled.logits - whole.logits).max()),
    }
    return tiled, metrics


def font(size, bold=False):
    """Use the fonts bundled with Matplotlib for the labels outside the page."""
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / filename), size)


def heatmap(logits):
    """Keep the score image at (0, 0) and append a fixed scale below it."""
    height, width = logits.shape
    # Reserve room for five labels without stretching the score image.
    width = max(width, 400)
    scores = torch.sigmoid(torch.from_numpy(logits)).numpy()
    colors = colormaps["inferno"]
    image = Image.new("RGB", (width, height + 110), "white")
    image.paste(Image.fromarray(colors(scores, bytes=True)[:, :, :3]))

    draw = ImageDraw.Draw(image)
    draw.text((width // 2, height + 22), "Sigmoid score", font=font(22), fill="black", anchor="mm")
    ramp = np.linspace(0, 1, width - 64)
    bar = colors(ramp, bytes=True)[:, :3]
    image.paste(Image.fromarray(np.tile(bar, (22, 1, 1))), (32, height + 44))
    for tick in (0, 0.25, 0.5, 0.75, 1):
        x = 32 + round(tick * (len(ramp) - 1))
        draw.text((x, height + 86), str(tick), font=font(20), fill="black", anchor="mm")
    return image


def save_views(folder, page, prediction, title):
    """Paste the exact PNG panels into a comparison without resampling."""
    folder.mkdir()
    height, width = page.shape
    mask = prediction.mask
    overlay = cv2.cvtColor(page, cv2.COLOR_GRAY2RGB)
    # Blend 60% red with 40% of the original intensity only at positive pixels.
    overlay[mask] = np.rint(0.4 * overlay[mask] + 0.6 * np.array([255, 0, 0]))
    panels = [
        ("original", "Grayscale input", Image.fromarray(page)),
        ("mask", "Binary mask", Image.fromarray(mask.astype(np.uint8) * 255)),
        ("overlay", "Predicted pixels in red", Image.fromarray(overlay)),
        ("heatmap", "Continuous scores", heatmap(prediction.logits)),
    ]

    column_width = max(panel.width for _, _, panel in panels)
    heading = font(36, True)
    sheet_width = max(2 * column_width + 120, int(heading.getlength(title)) + 80)
    sheet = Image.new("RGB", (sheet_width, 2 * height + 380), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((40, 28), title, font=heading, fill="#16283b")
    draw.text((40, 82), f"Tiny U-Net    /    fixed128    /    {width} × {height} px",
              font=font(24), fill="#435972")
    for i, (name, label, panel) in enumerate(panels):
        panel.save(folder / f"{name}.png")
        row, col = divmod(i, 2)
        x = 40 + col * (column_width + 40)
        y = 180 + row * (height + 80)
        draw.text((x, y - 44), label, font=font(26, True), fill="#16283b")
        sheet.paste(panel, (x, y))
    sheet.save(folder / "comparison.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Visualize Tiny U-Net predictions on a local image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/underline.pt"),
                        help="Local checkpoint (default models/underline.pt)")
    parser.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Also evaluate this rectangle, excluding the right and bottom edges")
    args = parser.parse_args(argv)
    try:
        gray = load_page(args.image)
        start = perf_counter()
        model = load_model(args.weights)
        load_ms = (perf_counter() - start) * 1000
    except ValueError as error:
        parser.error(str(error))

    if args.crop:
        left, top, right, bottom = args.crop
        if not (0 <= left < right <= gray.shape[1] and 0 <= top < bottom <= gray.shape[0]):
            parser.error("Expected a nonempty crop inside the input image")
        crop, transform = preprocessing.crop_page(gray, left, right, top, bottom)

    try:
        full_result, full_metrics = evaluate(gray, model)
        if args.crop:
            crop_result, crop_metrics = evaluate(crop, model)
    except ValueError as error:
        parser.error(str(error))

    report = {
        "source": str(args.image),
        "weights": str(args.weights),
        "parameters": sum(p.numel() for p in model.parameters()),
        "model_load_ms": load_ms,
        "timing": "CPU, one warm-up then median of three predictions per plan and input",
        "visualized_plan": "fixed128",
        "full": full_metrics,
    }

    # A new run directory keeps earlier comparisons intact.
    run = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    save_views(run / "full", gray, full_result, f"{args.image.name}   ·   Full image")
    if args.crop:
        overlap = full_result.mask[top:bottom, left:right]
        report.update({
            "crop": crop_metrics,
            "crop_bounds": args.crop,
            "photo_to_crop": transform.tolist(),
            "full_mask_pixels_inside_crop": int(overlap.sum()),
            "different_pixels_within_crop": int(np.count_nonzero(overlap != crop_result.mask)),
        })
        save_views(run / "crop", crop, crop_result, f"{args.image.name}   ·   Crop")
    summary = json.dumps(report, indent=2)
    (run / "diagnostics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Saved to {run}")


if __name__ == "__main__":
    main()
