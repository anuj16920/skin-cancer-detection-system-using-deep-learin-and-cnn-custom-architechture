"""
utils.py
--------
Shared utility functions: reproducibility, callbacks, directory setup.
"""

import os
import random
import numpy as np
import tensorflow as tf


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"[Utils] Random seed set to {seed}")


# ─────────────────────────────────────────────
# Directory helpers
# ─────────────────────────────────────────────
def ensure_dirs(*dirs):
    """Create directories if they don't exist."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────
# Keras callbacks
# ─────────────────────────────────────────────
def get_callbacks(
    model_save_path: str,
    csv_log_path:    str,
    patience:        int   = 7,
    lr_factor:       float = 0.3,
    lr_patience:     int   = 4,
    min_lr:          float = 1e-7,
):
    """
    Return a list of standard Keras callbacks.

    Callbacks included:
        - ModelCheckpoint : saves best model (val_loss)
        - EarlyStopping   : stops when val_loss stops improving
        - ReduceLROnPlateau: halves LR on plateau
        - CSVLogger       : logs epoch metrics to CSV

    Args:
        model_save_path : path for .keras / .h5 best-model file
        csv_log_path    : path for training log CSV
        patience        : EarlyStopping patience (epochs)
        lr_factor       : ReduceLROnPlateau reduction factor
        lr_patience     : ReduceLROnPlateau patience
        min_lr          : minimum learning rate

    Returns:
        list of tf.keras.callbacks.Callback
    """
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=model_save_path,
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,  # Save weights only to avoid serialization issues
        verbose=1,
    )

    # Early stopping disabled - training for full epochs
    # early_stop = tf.keras.callbacks.EarlyStopping(
    #     monitor="val_loss",
    #     patience=patience,
    #     restore_best_weights=True,
    #     verbose=1,
    # )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=lr_factor,
        patience=lr_patience,
        min_lr=min_lr,
        verbose=1,
    )

    # CSV logger disabled due to JSON serialization issues with custom loss
    # csv_logger = tf.keras.callbacks.CSVLogger(
    #     filename=csv_log_path,
    #     append=False,
    # )

    return [checkpoint, reduce_lr]


# ─────────────────────────────────────────────
# GPU diagnostics
# ─────────────────────────────────────────────
def print_gpu_info():
    """Print available GPU information."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            print(f"[Utils] GPU found: {gpu.name}")
        # Allow memory growth to avoid OOM on shared machines
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                print(f"[Utils] Memory growth error: {e}")
    else:
        print("[Utils] No GPU found — running on CPU.")
