import cv2
import matplotlib.pyplot as plt
import pytesseract
from pytesseract import Output


# --------------------------------------------------
# 1. Load photograph
# --------------------------------------------------

image = cv2.imread(
    "data/raw/eugenie_grandet/page_058.jpg"
)

if image is None:
    raise OSError("Could not load image. Check file path and format.")


# --------------------------------------------------
# 2. Convert to grayscale
# --------------------------------------------------

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# --------------------------------------------------
# 3. Define and extract region of interest
# --------------------------------------------------

x_start = 190
x_end = 870
y_start = 280
y_end = 1360

# Create an independent copy of the cropped region
cropped = gray[y_start:y_end, x_start:x_end].copy()


# --------------------------------------------------
# 4. Perform French OCR
# --------------------------------------------------

data = pytesseract.image_to_data(
    cropped,
    lang="fra",
    config="--oem 1 --psm 6",
    output_type=Output.DICT
)

print(data.keys())


# --------------------------------------------------
# 5. Prepare bounding box visualization
# --------------------------------------------------

# Convert grayscale to three channels for colored rectangles
visualization = cv2.cvtColor(
    cropped,
    cv2.COLOR_GRAY2BGR
)

# Temporary target words for padding experiments
# Include both possible OCR spellings of accaparer
target_words = {
    "sotte,",
    "torchons.",
    "minauderies",
    "açcaparer",
    "accaparer"
}

selected_words = []


# --------------------------------------------------
# 6. Extract word coordinates and confidence scores
# --------------------------------------------------

for i in range(len(data["text"])):

    # Keep only word-level predictions
    if data["level"][i] != 5:
        continue

    # Remove surrounding whitespace
    word = data["text"][i].strip()

    # Skip empty strings
    if not word:
        continue

    # Extract bounding box coordinates
    x = data["left"][i]
    y = data["top"][i]
    w = data["width"][i]
    h = data["height"][i]

    # Extract OCR confidence score
    confidence = data["conf"][i]

    # Store target words and their coordinates
    if word in target_words:
        selected_words.append((word, x, y, w, h))

    print(word, x, y, w, h, confidence)

    # Draw green bounding boxes around recognized words
    cv2.rectangle(
        visualization,
        (x, y),
        (x + w - 1, y + h - 1),
        (0, 255, 0),
        1
    )


# --------------------------------------------------
# 7. Save bounding box visualization
# --------------------------------------------------

success = cv2.imwrite(
    "data/processed/page_058_boxes.png",
    visualization
)

if not success:
    raise OSError("Could not save visualization")


# --------------------------------------------------
# 8. Compare word crops with different padding ratios
# --------------------------------------------------

# Prevent creating a subplot with zero rows
if not selected_words:
    raise ValueError("No target words found in OCR results")

padding_ratios = [0, 0.25, 0.5]

# Create one row per word and one column per padding ratio
fig, axes = plt.subplots(
    len(selected_words),
    len(padding_ratios),
    figsize=(12, 8),
    squeeze=False
)

# Iterate through selected words
for row, (word, x, y, w, h) in enumerate(selected_words):

    # Test each padding ratio
    for col, ratio in enumerate(padding_ratios):

        # Calculate additional pixels beneath the word
        bottom_padding = int(h * ratio)

        # Ensure the crop stays within image boundaries
        word_y_end = min(
            y + h + bottom_padding,
            cropped.shape[0]
        )

        # Extract word from the clean grayscale image
        word_image = cropped[y:word_y_end, x:x + w]

        # Display word without interpolation smoothing
        axes[row, col].imshow(
            word_image,
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest"
        )

        # Display word and padding percentage
        axes[row, col].set_title(
            f"{word} - {ratio:.0%} padding"
        )

        # Hide coordinate axes
        axes[row, col].axis("off")

plt.tight_layout()
plt.show()


# --------------------------------------------------
# 9. Display OCR bounding boxes
# --------------------------------------------------

plt.figure(figsize=(12, 16))

plt.imshow(
    cv2.cvtColor(visualization, cv2.COLOR_BGR2RGB)
)

plt.title("OCR Word Bounding Boxes")
plt.tight_layout()
plt.show()