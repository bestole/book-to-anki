# Book-to-Anki

When I read French novels, I underline unfamiliar words in black pen and later copy them into Anki by hand. I’m building Book-to-Anki so I can photograph a page and turn each marked word or phrase into a flashcard with its original sentence.

**Current status** — The Python prototype runs locally. It locates printed French words and shows how much of the handwriting survives when each word is cropped. Automatic underline detection and Anki export are still in development.

## Why the crop matters

On page 58 of Balzac’s *Eugénie Grandet*, Tesseract correctly read *torchons* but drew a box that left out the entire underline. A classifier trained on that crop would never see the mark it was supposed to learn.

The experiment extends each word box downward by 0%, 25% or 50% of its height. Here’s what happened on that page.

| Word | Observation |
| --- | --- |
| *sotte* | Adding 25% captured the underline. At 50%, letters from the next line appeared. |
| *torchons* | The original box missed the stroke. At 50%, most of the curve was visible. |
| *minauderies* | The original box already contained most of the underline. Extra padding picked up the next line. |
| *accaparer* | The pen stroke touched the printed letters. One OCR run read the word as *açcaparer*. |

These are observations from one photograph. You can compare the same page with and without perspective correction while keeping the OCR settings fixed.

## How it works

1. [src/preprocessing.py](src/preprocessing.py) uses OpenCV to load the photo, convert it to grayscale and crop the text column. The crop and the optional perspective correction each return a matrix describing how photo coordinates map to page coordinates.
2. [src/ocr.py](src/ocr.py) calls Tesseract through `pytesseract` with French language data and single-block layout. `image_to_data` returns a dictionary of columns. `extract_words` combines each nonempty word row into a `Word` dataclass. Python generates the constructor from the named fields, so callers can use `word.text`, `word.height` and `word.confidence`. List order preserves reading order, and each word retains its block, paragraph and line numbers.
3. [src/extraction.py](src/extraction.py) takes a grayscale page, a word and a bottom padding ratio. For a 23-pixel word, `bottom_ratio=0.5` adds 11 pixels because `int()` drops the fractional part. The crop stops at the page edge. NumPy indexes rows before columns, so the slice uses `page[y:bottom, x:right]`. Calling `.copy()` makes the result independent of the page.
4. [main.py](main.py) holds the page settings, prints the results, draws boxes on a separate color image and displays both Matplotlib figures. The `if __name__ == "__main__"` guard runs the pipeline when you execute the script. Importing the module leaves the pipeline idle so you can test individual steps.

The comparison uses a hand-picked set of OCR spellings in `target_words`. A green rectangle means Tesseract found printed text. It says nothing about whether the word is underlined.

## Run locally on macOS

Install Python 3, Git and Homebrew, then run the following in a terminal.

```bash
git clone https://github.com/bestole/book-to-anki.git
cd book-to-anki
python3 -m venv .venv
source .venv/bin/activate
brew install tesseract tesseract-lang
tesseract --list-langs
python -m pip install -r requirements.txt
mkdir -p data/raw/eugenie_grandet data/processed
```

Check that `fra` appears in the language list. Tesseract and its French language data are separate from the Python packages.

### Use your own photograph

The original book photos are excluded from Git. The defaults in [main.py](main.py) refer to a 1,215 × 1,620 pixel photograph of page 58.

1. Put a photo in `data/raw/eugenie_grandet/`. Use `page_058.jpg` or change `image_path` in `main.py` to match your filename. Set `overlay_path` to choose where the box image is saved.
2. Adjust `x_start`, `x_end`, `y_start` and `y_end` to enclose the text column. Coordinates start at the top left. The right and bottom limits are exclusive.
3. Replace `target_words` with words from your page. Matching is exact, including capitalization, accents and punctuation.
4. From the repository root, run `python main.py`.

### Optional perspective correction

Leave `use_perspective = False` in `main.py` for the original crop. Set it to `True` to use the four page corners in place of the crop bounds. For a different photo, update `page_corners` clockwise from the top left and choose the output size with `page_width` and `page_height`.

`cv2.getPerspectiveTransform` pairs each photo corner with a corner of the output rectangle and returns a 3 × 3 matrix. `cv2.warpPerspective` uses it to sample the color photo onto that rectangle before grayscale conversion. This matches [the perspective experiment](experiments/perspective.py). Check the overlay for straight lines and missing page edges. Changing the geometry can also change OCR spellings and which targets appear.

### Inspect the results

- **Terminal** — Each row contains the text, x, y, width, height and OCR confidence. Coordinates are relative to the cropped or corrected page.
- **Saved image** — `data/processed/page_058_boxes.png` shows all recognized word boxes. Each run overwrites this file.
- **Plot windows** — The first compares padding for selected words. Close it to see the full overlay.

If you see `No target words found in OCR results`, check the terminal for the spellings Tesseract returned. Copy a few into `target_words` and rerun. The script saves the box overlay before checking for matches.

## Roadmap

- Measure how perspective correction and padding affect word crops across three annotated books.
- Build a labeling tool for individual words and phrases that span lines.
- Train a small convolutional neural network to detect underlines and compare it with an OpenCV baseline on a held-out book.
- Add sentence extraction, vocabulary review, duplicate checking and Anki export.
