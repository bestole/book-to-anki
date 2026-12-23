"""Plan full-width input and output strips in padded page coordinates."""

from dataclasses import dataclass

GRID = 4  # Two successive 2x2 pooling layers.
CONTEXT = 24  # Neighboring rows needed by this TinyUNet.
STRIP_HEIGHT = 128
DEFAULT_PLAN = "fixed128"


@dataclass(frozen=True)
class Band:
    """Both ranges include start and exclude stop, like Python slices."""

    read_start: int
    read_stop: int
    keep_start: int
    keep_stop: int


def plan_bands(height: int, plan: str = DEFAULT_PLAN) -> list[Band]:
    """Partition the padded height. Only the input ranges may overlap."""
    if height <= 0 or height % GRID:
        raise ValueError("Padded height must be a positive multiple of four")
    if plan == "page":
        return [Band(0, height, 0, height)]
    if plan != DEFAULT_PLAN:
        raise ValueError(f"Unknown inference plan {plan!r}")

    bands = []
    for start in range(0, height, STRIP_HEIGHT):
        stop = min(start + STRIP_HEIGHT, height)
        bands.append(Band(max(0, start - CONTEXT), min(height, stop + CONTEXT), start, stop))
    return bands
