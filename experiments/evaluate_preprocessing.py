import cv2
import pytesseract
import numpy as np
from pytesseract import Output

def evaluate_ocr(image, name):
    data = pytesseract.image_to_data(
        image,
        lang="fra",
        config="--oem 1 --psm 6",
        output_type=Output.DICT
    )

    words = []
    confidences = []

    print(f"\n--- {name} ---")

    for i in range(len(data["text"])):
        if data["level"][i] != 5:
            continue

        word = data["text"][i].strip()

        if not word:
            continue

        confidence = float(data["conf"][i])

        words.append(word)
        confidences.append(confidence)

        normalized = word.lower().strip(".,;:!?")

        if normalized in target_words:
            print(
                f"Target: {word}, "
                f"Confidence: {confidence}, "
                f"Height: {data['height'][i]}"
            )

    normalized_words = {
        word.lower().strip(".,;:!?")
        for word in words
    }

    found = target_words.intersection(normalized_words)
    missing = target_words.difference(normalized_words)

    print("Total words:", len(words))
    print("Mean confidence:", np.mean(confidences))
    print("Targets found:", found)
    print("Targets missing:", missing)
    print("Target recognition:", len(found), "/", len(target_words))

    print("\nRecognized text:")
    print(" ".join(words))

    return data

original = cv2.imread(
    "data/raw/eugenie_grandet/page_058.jpg"
)

corrected = cv2.imread(
    "data/processed/page_058_corrected.png"
)

if original is None or corrected is None:
    raise OSError("Could not load images")

original_gray = cv2.cvtColor(
    original, cv2.COLOR_BGR2GRAY
)

corrected_gray = cv2.cvtColor(
    corrected, cv2.COLOR_BGR2GRAY
)

original_crop = original_gray[280:1360, 190:870]

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 10))

axes[0].imshow(original_crop, cmap="gray")
axes[0].set_title("Original OCR input")

axes[1].imshow(corrected_gray, cmap="gray")
axes[1].set_title("Corrected OCR input")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

target_words = {
    "sotte",
    "torchons",
    "minauderies",
    "accaparer"
}

original_data = evaluate_ocr(
    original_crop,
    "Original"
)

corrected_data = evaluate_ocr(
    corrected_gray,
    "Perspective corrected"
)

