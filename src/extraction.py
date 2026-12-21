"""Extract clean word images from the page used for OCR."""


def extract_word_image(page, word, bottom_ratio=0):
    """Extend the box downward by a fraction of the word's height."""
    if bottom_ratio < 0:
        raise ValueError("Bottom padding must be nonnegative")

    padding = int(word.height * bottom_ratio)
    bottom = min(word.y + word.height + padding, page.shape[0])
    right = word.x + word.width
    return page[word.y:bottom, word.x:right].copy()
