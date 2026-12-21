import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("data/raw/eugenie_grandet/page_058.jpg")

if image is None:
    raise OSError("Could not load image")

# Source corners in clockwise order
source = np.array([
    [106, 175],    # Top left
    [890, 163],    # Top right
    [884, 1409],   # Bottom right
    [89, 1464]     # Bottom left
], dtype=np.float32)

width = 797
height = 1289

# Destination corners in the same order
destination = np.array([
    [0, 0],
    [width - 1, 0],
    [width - 1, height - 1],
    [0, height - 1]
], dtype=np.float32)

matrix = cv2.getPerspectiveTransform(source, destination)

corrected = cv2.warpPerspective(
    image,
    matrix,
    (width, height)
)

print("Original shape:", image.shape)
print("Source:\n", source)
print("Destination:\n", destination)
print("Transformation matrix:\n", matrix)

# Visualize the selected source region
visualization = image.copy()

cv2.polylines(
    visualization,
    [source.astype(np.int32)],
    True,
    (0, 255, 0),
    3
)

# Compare original and corrected images
fig, axes = plt.subplots(1, 2, figsize=(12, 10))

axes[0].imshow(cv2.cvtColor(visualization, cv2.COLOR_BGR2RGB))
axes[0].set_title("Original with selected corners")

axes[1].imshow(cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB))
axes[1].set_title("Perspective corrected")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

cv2.imwrite(
    "data/processed/page_058_corrected.png",
    corrected
)

saved = cv2.imwrite(
    "data/processed/page_058_corrected.png",
    corrected
)

if not saved:
    raise OSError("Failed to save corrected image")

print("Corrected image saved successfully")

plt.show()