"""French OCR and word-level results in page coordinates."""

from dataclasses import dataclass

import pytesseract
from pytesseract import Output


@dataclass
class Word:
    """One OCR result, with a box measured from the page's top left."""

    text: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    block: int
    paragraph: int
    line: int


def run_ocr(page):
    """Read French text as a single block and return Tesseract's columns."""
    return pytesseract.image_to_data(
        page,
        lang="fra",
        config="--oem 1 --psm 6",
        output_type=Output.DICT,
    )


def extract_words(data):
    """Keep nonempty word rows in Tesseract's reading order."""
    words = []
    for i, text in enumerate(data["text"]):
        # Level 5 identifies words. Other rows describe larger regions.
        if data["level"][i] != 5:
            continue
        text = text.strip()
        if not text:
            continue

        words.append(Word(
            text=text,
            x=data["left"][i],
            y=data["top"][i],
            width=data["width"][i],
            height=data["height"][i],
            confidence=data["conf"][i],
            block=data["block_num"][i],
            paragraph=data["par_num"][i],
            line=data["line_num"][i],
        ))
    return words
