"""Offline, pre-OCR underline segmentation on a grayscale page."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .regions import DEFAULT_PLAN, GRID, plan_bands
from .unet import TinyUNet


@dataclass(frozen=True)
class Prediction:
    """Raw float32 scores in the original page coordinates."""

    logits: np.ndarray

    def __post_init__(self):
        if not np.isfinite(self.logits).all():
            raise ValueError("Model produced non-finite logits (NaN or infinity)")

    @property
    def mask(self) -> np.ndarray:
        """A zero logit corresponds to a sigmoid output of 0.5."""
        return self.logits >= 0


def load_model(weights: str | Path) -> TinyUNet:
    """Load compatible local weights on the CPU."""
    model = TinyUNet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict(page: np.ndarray, model: torch.nn.Module, plan: str = DEFAULT_PLAN) -> Prediction:
    """Score each pixel once in the assembled output, without resizing the page."""
    if (
        not isinstance(page, np.ndarray)
        or page.ndim != 2
        or page.dtype != np.uint8
        or not page.size
    ):
        raise ValueError("Expected a nonempty uint8 grayscale page")

    height, width = page.shape
    # Extend only the bottom and right to preserve the top-left origin.
    padded = cv2.copyMakeBorder(
        page, 0, -height % GRID, 0, -width % GRID, cv2.BORDER_REPLICATE
    )
    bands = plan_bands(len(padded), plan)
    # Add batch and channel dimensions after converting bytes to floats.
    pixels = torch.from_numpy(padded).float().div_(255.0)[None, None]
    scores = np.empty(padded.shape, dtype=np.float32)
    model.eval()
    for band in bands:
        strip = pixels[:, :, band.read_start:band.read_stop, :]
        logits = model(strip)
        if logits.shape != strip.shape:
            raise ValueError("Expected one logit per input pixel")

        # Convert the retained page rows to indices within this strip.
        start = band.keep_start - band.read_start
        stop = band.keep_stop - band.read_start
        scores[band.keep_start:band.keep_stop] = logits[0, 0, start:stop].numpy()

    return Prediction(scores[:height, :width])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Save a page's predicted underlines as a new PNG.")
    parser.add_argument("image", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", choices=(DEFAULT_PLAN, "page"), default=DEFAULT_PLAN)
    args = parser.parse_args(argv)

    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose a new output path ending in .png")
    if not args.weights.is_file():
        parser.error("Provide a local weights file")
    page = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
    if page is None or page.dtype != np.uint8:
        parser.error("Expected a readable 8-bit image")

    try:
        prediction = predict(page, load_model(args.weights), args.plan)
    except ValueError as error:
        parser.error(str(error))
    ok, encoded = cv2.imencode(".png", prediction.mask.astype(np.uint8) * 255)
    if not ok:
        parser.error("Could not encode output PNG")
    try:
        # Exclusive creation also protects a file created while inference was running.
        with args.output.open("xb") as output:
            output.write(encoded)
    except OSError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
