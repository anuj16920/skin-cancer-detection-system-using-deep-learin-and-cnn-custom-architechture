"""
Quick script to organize ISBI2016 images into benign/malignant folders.
WARNING: This uses random split for testing purposes only!
"""
import os
import shutil
import random
from pathlib import Path

# Set seed for reproducibility
random.seed(42)

# Source and destination
source_dir = "ISBI2016_ISIC_Part3_Training_Data"
dest_dir = "data"

# Create destination folders
benign_dir = os.path.join(dest_dir, "benign")
malignant_dir = os.path.join(dest_dir, "malignant")
os.makedirs(benign_dir, exist_ok=True)
os.makedirs(malignant_dir, exist_ok=True)

# Get all images
images = [f for f in os.listdir(source_dir) if f.endswith('.jpg')]
print(f"Found {len(images)} images")

# Shuffle and split (60% benign, 40% malignant for some imbalance)
random.shuffle(images)
split_point = int(len(images) * 0.6)

benign_images = images[:split_point]
malignant_images = images[split_point:]

print(f"Copying {len(benign_images)} images to benign/")
for img in benign_images:
    src = os.path.join(source_dir, img)
    dst = os.path.join(benign_dir, img)
    shutil.copy2(src, dst)

print(f"Copying {len(malignant_images)} images to malignant/")
for img in malignant_images:
    src = os.path.join(source_dir, img)
    dst = os.path.join(malignant_dir, img)
    shutil.copy2(src, dst)

print("\nData organization complete!")
print(f"Benign: {len(os.listdir(benign_dir))} images")
print(f"Malignant: {len(os.listdir(malignant_dir))} images")
