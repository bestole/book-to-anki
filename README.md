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

These are observations from one photograph. The next experiment will compare the same page before and after perspective correction, keeping the OCR settings fixed.

## How it works

1. **OpenCV** loads a photograph, converts it to grayscale and crops the text column.
2. **Tesseract**, called through **pytesseract**, reads French text as a single block. It returns each word’s position, dimensions and recognition confidence.
3. **NumPy** slices word images from the original grayscale crop so the green debugging rectangles never enter the samples.
4. **Matplotlib** displays the padding comparisons and the page with word boxes.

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

1. Put a photo in `data/raw/eugenie_grandet/`. Use `page_058.jpg` or change the path in `cv2.imread()` to match your filename.
2. Adjust `x_start`, `x_end`, `y_start` and `y_end` to enclose the text column. Coordinates start at the top left. The right and bottom limits are exclusive.
3. Replace `target_words` with words from your page. Matching is exact, including capitalization, accents and punctuation.
4. From the repository root, run `python main.py`.

### Inspect the results

- **Terminal** — Each row contains the text, x, y, width, height and OCR confidence. Coordinates are relative to the cropped page.
- **Saved image** — `data/processed/page_058_boxes.png` shows all recognized word boxes. Each run overwrites this file.
- **Plot windows** — The first compares padding for selected words. Close it to see the full overlay.

If you see `No target words found in OCR results`, check the terminal for the spellings Tesseract returned. Copy a few into `target_words` and rerun. The script saves the box overlay before checking for matches.

## Roadmap

- Measure how perspective correction and padding affect word crops across three annotated books.
- Build a labeling tool for individual words and phrases that span lines.
- Train a small convolutional neural network to detect underlines and compare it with an OpenCV baseline on a held-out book.
- Add sentence extraction, vocabulary review, duplicate checking and Anki export.
