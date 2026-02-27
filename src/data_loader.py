"""
data_loader.py
--------------
Handles all data loading, preprocessing, augmentation, and splitting
for the ISIC skin cancer classification dataset.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import glob


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
AUTOTUNE = tf.data.AUTOTUNE
IMG_SIZE  = 224


# ─────────────────────────────────────────────
# Augmentation layer (applied only during training)
# ─────────────────────────────────────────────
def build_augmentation_pipeline():
    """Return a Keras Sequential augmentation model."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.2),
    ], name="augmentation")


# ─────────────────────────────────────────────
# Image loading helpers
# ─────────────────────────────────────────────
def load_and_preprocess_image(path: str, label: int):
    """Read, decode, resize, and normalise a single image."""
    raw   = tf.io.read_file(path)
    image = tf.image.decode_jpeg(raw, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    # EfficientNet expects pixel values in [0, 255] — scaling handled inside the model
    image = tf.cast(image, tf.float32)
    return image, label


def load_and_preprocess_image_augmented(augment_fn):
    """Return a mapping function that also applies augmentation."""
    def _map(path, label):
        image, label = load_and_preprocess_image(path, label)
        image = augment_fn(image, training=True)
        return image, label
    return _map


# ─────────────────────────────────────────────
# Dataset builder
# ─────────────────────────────────────────────
def build_tf_dataset(
    paths:      list,
    labels:     list,
    batch_size: int,
    augment:    bool = False,
    shuffle:    bool = False,
    cache:      bool = False,
):
    """
    Create a tf.data.Dataset from file paths and integer labels.

    Args:
        paths      : list of image file paths
        labels     : list of integer labels (0 = Benign, 1 = Malignant)
        batch_size : mini-batch size
        augment    : whether to apply random augmentation
        shuffle    : whether to shuffle (use True for training)
        cache      : whether to cache dataset in memory

    Returns:
        tf.data.Dataset
    """
    ds = tf.data.Dataset.from_tensor_slices(
        (list(paths), list(labels))
    )

    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), reshuffle_each_iteration=True)

    augment_fn = build_augmentation_pipeline()

    if augment:
        ds = ds.map(load_and_preprocess_image_augmented(augment_fn),
                    num_parallel_calls=AUTOTUNE)
    else:
        ds = ds.map(load_and_preprocess_image,
                    num_parallel_calls=AUTOTUNE)

    if cache:
        ds = ds.cache()

    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds


# ─────────────────────────────────────────────
# Path collection from folder structure
# ─────────────────────────────────────────────
def collect_paths_and_labels(data_dir: str):
    """
    Walk <data_dir> which must have sub-folders named 'benign' and 'malignant'.

    Expected layout:
        data/
          benign/      *.jpg | *.png
          malignant/   *.jpg | *.png

    Returns:
        paths  : np.ndarray of file paths
        labels : np.ndarray of int labels  (0 = benign, 1 = malignant)
    """
    class_map = {"benign": 0, "malignant": 1}
    paths, labels = [], []

    for class_name, label in class_map.items():
        folder = os.path.join(data_dir, class_name)
        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Expected folder '{folder}' not found. "
                "Please organise your data as data/benign/ and data/malignant/."
            )
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for fp in glob.glob(os.path.join(folder, ext)):
                paths.append(fp)
                labels.append(label)

    if len(paths) == 0:
        raise RuntimeError(
            f"No images found under '{data_dir}'. "
            "Check that your images are inside data/benign/ or data/malignant/."
        )

    return np.array(paths), np.array(labels)


# ─────────────────────────────────────────────
# Stratified split
# ─────────────────────────────────────────────
def split_dataset(paths, labels, val_size=0.15, test_size=0.15, seed=42):
    """
    Stratified split into train / val / test.

    Args:
        paths    : array of file paths
        labels   : array of integer labels
        val_size : fraction for validation
        test_size: fraction for test
        seed     : random seed for reproducibility

    Returns:
        (train_paths, val_paths, test_paths,
         train_labels, val_labels, test_labels)
    """
    # First split out test set
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        paths, labels,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )

    # Split remaining into train / val
    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp,
        test_size=relative_val,
        stratify=y_tmp,
        random_state=seed,
    )

    print(f"[DataLoader] Train : {len(X_train)} images "
          f"(benign={sum(y_train==0)}, malignant={sum(y_train==1)})")
    print(f"[DataLoader] Val   : {len(X_val)}   images "
          f"(benign={sum(y_val==0)},   malignant={sum(y_val==1)})")
    print(f"[DataLoader] Test  : {len(X_test)}  images "
          f"(benign={sum(y_test==0)},  malignant={sum(y_test==1)})")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────
# Class-weight computation
# ─────────────────────────────────────────────
def compute_class_weights(labels):
    """
    Compute balanced class weights to handle class imbalance.

    Returns:
        dict {0: weight_benign, 1: weight_malignant}
    """
    classes = np.unique(labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels,
    )
    cw = dict(zip(classes.tolist(), weights.tolist()))
    print(f"[DataLoader] Class weights: {cw}")
    return cw


# ─────────────────────────────────────────────
# Public convenience function
# ─────────────────────────────────────────────
def get_datasets(data_dir: str, batch_size: int = 32, seed: int = 42):
    """
    End-to-end data pipeline.

    Args:
        data_dir   : path to root data folder (contains benign/ and malignant/)
        batch_size : mini-batch size
        seed       : random seed

    Returns:
        train_ds, val_ds, test_ds : tf.data.Dataset objects
        class_weights             : dict for model.fit
        (test_paths, test_labels) : raw arrays for evaluation
    """
    paths, labels = collect_paths_and_labels(data_dir)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        paths, labels, seed=seed
    )
    class_weights = compute_class_weights(y_train)

    train_ds = build_tf_dataset(X_train, y_train, batch_size,
                                 augment=True, shuffle=True)
    val_ds   = build_tf_dataset(X_val,   y_val,   batch_size,
                                 augment=False, shuffle=False)
    test_ds  = build_tf_dataset(X_test,  y_test,  batch_size,
                                 augment=False, shuffle=False)

    return train_ds, val_ds, test_ds, class_weights, (X_test, y_test)
