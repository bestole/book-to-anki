import cv2
import matplotlib.pyplot as plt

#read image andh check if there
image = cv2.imread(
    "data/raw/eugenie_grandet/page_058.jpg"
)

if image is None:
    raise FileNotFoundError("Could not load image")

print("Type:", type(image))
print("Shape:", image.shape)
print("Data type:", image.dtype)
print("First pixel:", image[0, 0])
print("Memory usage:", image.nbytes)

#convert from OpenCV's BGR format to RGB format for displaying with matplotlib
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 12))
plt.imshow(rgb_image)
plt.title("Original Book Photograph")
plt.show()