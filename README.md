# Book-to-Anki

When I read French novels, I underline unfamiliar words in black pen and later copy them into Anki by hand. I’m building Book-to-Anki so I can photograph a page and turn each marked word or phrase into a flashcard with its original sentence.

**Current status** — The Python prototype runs locally. It locates printed French words and shows how much of the handwriting survives when each word is cropped. A separate optional CNN predicts underline pixels before OCR. Its accuracy on real handwriting is unknown. Anki export is still in development.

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

## Predict underlines before OCR

The optional detector accepts an entire page without words or boxes. It runs offline on
the CPU. The [OpenCV baseline](src/detectors/opencv_detector.py) still works on word
crops, and `main.py` still runs the OCR experiment. Neither requires PyTorch.

Use the project's existing NumPy and OpenCV packages. For the CNN, add PyTorch
(tested with 2.9.1 on Python 3.12). For offline setup, put the matching CPU wheel
and its dependencies in a local directory such as `wheels/`. Supply a trusted local
TinyUNet state dictionary, a mapping from layer names to learned tensors. Weights
are separate from the repository. The command never fetches them.

```bash
python -m pip install --no-index --find-links wheels torch==2.9.1
python -B -m unittest discover -v
python -B -m src.detectors.cnn_detector page.png models/underline.pt mask.png
python -B -m src.detectors.cnn_detector page.png models/underline.pt whole.png --plan page
```

Replace the example paths with yours. Start with a cropped 8-bit page at its original
scale. The CLI reads it in grayscale and creates a new 8-bit PNG with 0 for background
and 255 for predicted ink. It refuses to replace a file. Whole-page inference uses
more memory on tall pages. Tests generate their own inputs and weights. Without
PyTorch, the planner tests run and the CNN tests skip.

To inspect the raw scores, pass a nonempty 2D `uint8` NumPy array to the Python API.

```python
from src.detectors.cnn_detector import load_model, load_page, predict

page = load_page("page.png")
model = load_model("models/underline.pt")
result = predict(page, model)
print(result.logits.shape, result.logits.dtype)  # page.shape, float32
print(result.mask.shape, result.mask.dtype)      # page.shape, bool
```

### Compare predictions on a photograph

From the repository root, supply an 8-bit image and a compatible local checkpoint.
Both CNN commands use `load_page` to decode color and then convert to grayscale.
This keeps the pixels identical across commands, including for color JPEGs.
The visualizer defaults to `models/underline.pt`. Use `--weights` for another path.

```bash
python -B -m experiments.visualize_cnn page.png
python -B -m experiments.visualize_cnn page.png --weights models/other.pt
```

The default run evaluates the full image. To reproduce the page 58 comparison
with the original crop, add `--crop LEFT TOP RIGHT BOTTOM`. The right and bottom
edges are exclusive. Use the same local weights for both commands.

```bash
python -B -m experiments.visualize_cnn data/raw/eugenie_grandet/page_058.jpg \
  --weights models/underline.pt --crop 190 280 870 1360
```

Each run prints a new directory under `data/processed/cnn_eval/`. Open
`full/comparison.png` and, when requested, `crop/comparison.png` to compare
the input, binary mask, red overlay and sigmoid heatmap. The legend sits
below the image. Narrow images have extra white space on the right, with
the first pixel still at (0, 0). The `diagnostics.json` file records paths,
dimensions, timings, agreement between inference plans and any crop transform.

### From pixels to a mask

1. [Inference](src/detectors/cnn_detector.py) uses `cv2.copyMakeBorder` to repeat up
   to three edge rows and columns at the bottom and right. Two rounds of halving
   require multiples of four so that doubling restores the same sizes. The origin
   stays fixed. `torch.from_numpy` wraps the pixels as a tensor. Converting to float
   and dividing by 255 maps black to 0 and white to 1. Two leading dimensions
   represent one image and one grayscale channel.
2. [TinyUNet](src/detectors/unet.py) slides learned 3×3 filters over neighborhoods
   (`Conv2d`). Each channel records a different pattern. `ReLU` sets negative
   responses to zero. `max_pool2d` keeps the strongest response in each 2×2 group,
   so deeper layers can see a wider area. On the way back up, `interpolate` repeats
   values to double the resolution and `torch.cat` joins them with the earlier
   fine detail. These connections help position thin strokes. A final 1×1 filter
   combines the channels into one signed score, or **logit**, per pixel.
3. The [planner](src/detectors/regions.py) uses the full width. The default
   `fixed128` keeps 128 rows per strip or fewer at the end. It reads up to 24
   extra rows on each side so predictions near a cut can use real neighbors.
   Discarding the outer predictions avoids using scores that saw an artificial
   boundary. Aligned starts keep the same groups of four rows as `page`.
   Recheck both the context and grid if the network changes.
4. Inference joins the central scores, trims the padding, and exposes the
   **segmentation mask** as `logits >= 0`. This is equivalent to applying a
   sigmoid and testing for at least 0.5. The raw logits remain available.
   A high score alone gives no guarantee of accuracy on real photos.

For a 259-row page, padding adds one row. A stroke crossing row 128 is visible
in both of the first two inputs. The first supplies row 127. The second supplies
rows 128 and 129 from its local rows 24 and 25. All ranges exclude the stop.

```text
Read page rows    Keep page rows   Take local rows
  0..152            0..128           0..128
104..260          128..256          24..152
232..260          256..260          24..28
```

Trimming removes row 259, leaving the original rows 0 through 258.
Agreement with whole-page inference checks assembly. Measuring handwriting
accuracy requires independently reviewed real pages.

## Roadmap

- Measure how perspective correction and padding affect word crops across three annotated books.
- Build a labeling tool for individual words and phrases that span lines.
- Train a small convolutional neural network to detect underlines and compare it with an OpenCV baseline on a held-out book.
- Add sentence extraction, vocabulary review, duplicate checking and Anki export.
