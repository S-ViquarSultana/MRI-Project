import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from skimage.exposure import match_histograms

# Define paths
dataset_path = "C:\\Users\\viqua\\OneDrive\\Desktop\\Ab-MRI project\\archive\\Training"  # Update this with the actual path
classes = ["glioma", "meningioma", "notumor", "pituitary"]

# Image settings
IMG_SIZE = (224, 224)  # Resizing images to a standard size

def load_images():
    images, labels = [], []
    reference_images = []
    for label, cls in enumerate(classes):
        cls_path = os.path.join(dataset_path, cls)
        for img_name in os.listdir(cls_path):
            img_path = os.path.join(cls_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # Load as grayscale
            img = cv2.resize(img, IMG_SIZE)  # Resize
            img = img / 255.0  # Normalize pixel values
            
            if cls == "notumor":  # Collect reference images from "no tumor" class
                reference_images.append(img)
            
            images.append(img)
            labels.append(label)
    
    # Compute the average reference image for histogram matching
    reference_image = np.mean(reference_images, axis=0) if reference_images else None
    return np.array(images), np.array(labels), reference_image

# Load images, labels, and reference image
X, y, reference_image = load_images()
X = X.reshape(-1, 224, 224, 1)  # Reshape for CNN input

# Apply Histogram Matching
if reference_image is not None:
    X = np.array([match_histograms(img.squeeze(), reference_image, channel_axis=-1) for img in X])
    X = X.reshape(-1, 224, 224, 1)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

# Data Augmentation
data_gen = ImageDataGenerator(rotation_range=20, width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1, horizontal_flip=True)

def show_sample_images():
    fig, axes = plt.subplots(1, 5, figsize=(15, 5))
    for i in range(5):
        axes[i].imshow(X_train[i].squeeze(), cmap='gray')
        axes[i].axis('off')
    plt.show()

show_sample_images()

print(f"Dataset Loaded: {X_train.shape[0]} training, {X_val.shape[0]} validation, {X_test.shape[0]} test images")

# Save preprocessed data
np.save("X_train.npy", X_train)
np.save("X_val.npy", X_val)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_val.npy", y_val)
np.save("y_test.npy", y_test)

print("Preprocessed data saved successfully.")


