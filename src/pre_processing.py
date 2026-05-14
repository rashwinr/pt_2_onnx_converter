import cv2
import os
import numpy as np
import pandas as pd
from torchvision import transforms
import matplotlib.pyplot as plt
from skimage import io
from exif import Image


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0, 0, 0], [1, 1, 1]) # Normalization as per ImageNet weights were not used in this case
])

img_path = r"path\to\your\image.jpg"  # Replace with your image path
img_storage_path = r"path\where\you\want\your\pre-processed\image\to\be\stored.jpg"

img = cv2.imread(img_path)
img = cv2.resize(img, (256, 256), interpolation = cv2.INTER_CUBIC) # Resize to 256x256 as required by the model
img = img.astype(np.float32) 
b, g, r = cv2.split(img) # Split the image into its BGR channels 

# Calculate the mean of each channel
b_mean = cv2.mean(b)[0]
g_mean = cv2.mean(g)[0]
r_mean = cv2.mean(r)[0]

# Calculate the scaling factors
scale_r = 128.0/r_mean if r_mean != 0 else 1.0
scale_g = 128.0/g_mean if g_mean != 0 else 1.0
scale_b = 128.0/b_mean if b_mean != 0 else 1.0

# Scale each channel such that the mean becomes 128
r = cv2.multiply(r, scale_r)
g = cv2.multiply(g, scale_g)
b = cv2.multiply(b, scale_b)

# Clip the values to ensure they are within the valid range [0, 255]
clipped_b = cv2.min(cv2.max(b, 0.0), 255.0)
clipped_g = cv2.min(cv2.max(g, 0.0), 255.0)
clipped_r = cv2.min(cv2.max(r, 0.0), 255.0)
clipped_img = cv2.merge([clipped_b, clipped_g, clipped_r])

# The following pre-processing was added to maintain precision between phone and server.
b12, g12, r12 = cv2.split(clipped_img)
b12_round, g12_round, r12_round = np.round(b12, 1), np.round(g12, 1), np.round(r12, 1)
clipped_img = cv2.merge([b12_round, g12_round, r12_round])
clipped_img_uint8 = cv2.convertScaleAbs(clipped_img)

# Convert the image to RGB format for further processing
final_img = cv2.cvtColor(clipped_img_uint8, cv2.COLOR_BGR2RGB)
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(io.imread(img_path))
plt.title("Original image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(final_img)
plt.title("Pre-processed (white-balanced) image")
plt.axis('off')

plt.tight_layout()
plt.show()

# Convert the image to a tensor to pass it to the model. 
#img = transform(final_img)



