"""
model.py
--------
Defines the EfficientNetB0-based binary classification model,
custom Focal Loss, and custom F1-Score metric.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, applications


# ─────────────────────────────────────────────
# Custom Focal Loss
# ─────────────────────────────────────────────
class FocalLoss(tf.keras.losses.Loss):
    """
    Binary Focal Loss for handling class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma : focusing parameter (default 2.0)
        alpha : balance parameter   (default 0.25)
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25,
                 name: str = "focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, y_pred, sample_weight=None):
        y_true  = tf.cast(y_true, tf.float32)
        y_pred  = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())

        # Standard binary cross-entropy term
        bce = -(y_true * tf.math.log(y_pred) +
                (1 - y_true) * tf.math.log(1 - y_pred))

        # Probability of the true class
        p_t   = y_true * y_pred + (1 - y_true) * (1 - y_pred)

        # Alpha weighting
        alpha_t = y_true * self.alpha + (1 - y_true) * (1 - self.alpha)

        focal_weight = alpha_t * tf.pow(1.0 - p_t, self.gamma)
        loss = focal_weight * bce
        
        # Apply sample weights if provided
        if sample_weight is not None:
            loss = loss * sample_weight
        
        return tf.reduce_mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update({"gamma": self.gamma, "alpha": self.alpha})
        return config


# ─────────────────────────────────────────────
# Custom F1-Score metric
# ─────────────────────────────────────────────
class F1Score(tf.keras.metrics.Metric):
    """
    Streaming F1-Score metric for binary classification.
    Computed from precision and recall accumulators.
    """

    def __init__(self, name: str = "f1_score", threshold: float = 0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold  = threshold
        self.true_pos   = self.add_weight("true_pos",  initializer="zeros")
        self.false_pos  = self.add_weight("false_pos", initializer="zeros")
        self.false_neg  = self.add_weight("false_neg", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
        y_pred = tf.cast(y_pred >= self.threshold, tf.float32)
        y_pred = tf.reshape(y_pred, [-1])

        self.true_pos.assign_add(tf.reduce_sum(y_true * y_pred))
        self.false_pos.assign_add(tf.reduce_sum((1 - y_true) * y_pred))
        self.false_neg.assign_add(tf.reduce_sum(y_true * (1 - y_pred)))

    def result(self):
        precision = self.true_pos / (self.true_pos + self.false_pos + tf.keras.backend.epsilon())
        recall    = self.true_pos / (self.true_pos + self.false_neg + tf.keras.backend.epsilon())
        f1 = 2 * precision * recall / (precision + recall + tf.keras.backend.epsilon())
        return f1

    def reset_state(self):
        self.true_pos.assign(0.0)
        self.false_pos.assign(0.0)
        self.false_neg.assign(0.0)

    def get_config(self):
        config = super().get_config()
        config.update({"threshold": self.threshold})
        return config


# ─────────────────────────────────────────────
# Model builder
# ─────────────────────────────────────────────
def build_model(
    img_size:    int   = 224,
    dropout_1:   float = 0.5,
    dropout_2:   float = 0.3,
    use_focal:   bool  = False,
    learning_rate: float = 1e-4,
    freeze_base: bool  = True,
) -> tf.keras.Model:
    """
    Build the EfficientNetB0 transfer-learning model.

    Architecture:
        Input (224, 224, 3)
        → EfficientNetB0 (pretrained, no top)
        → GlobalAveragePooling2D
        → BatchNormalization
        → Dense(256, relu)
        → Dropout(dropout_1)
        → Dense(128, relu)
        → Dropout(dropout_2)
        → Dense(1, sigmoid)

    Args:
        img_size      : spatial resolution (square)
        dropout_1     : dropout after first Dense layer
        dropout_2     : dropout after second Dense layer
        use_focal     : if True, compile with FocalLoss; else BinaryCrossentropy
        learning_rate : Adam learning rate
        freeze_base   : freeze EfficientNet weights initially

    Returns:
        Compiled tf.keras.Model
    """
    # ── Input ───────────────────────────────
    inputs = layers.Input(shape=(img_size, img_size, 3), name="input_image")

    # EfficientNet expects pixel values in [0, 255] and applies its own
    # normalisation internally when include_top=False.
    # We pass the raw [0,255] float tensor directly.
    base_model = applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs,
    )
    base_model.trainable = not freeze_base  # freeze during warm-up phase

    # ── Custom head ─────────────────────────
    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn")(x)

    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.Dropout(dropout_1, name="dropout_1")(x)

    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.Dropout(dropout_2, name="dropout_2")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="SkinCancerNet")

    # ── Loss ────────────────────────────────
    loss_fn = (
        FocalLoss(gamma=2.0, alpha=0.25)
        if use_focal
        else tf.keras.losses.BinaryCrossentropy()
    )

    # ── Metrics ─────────────────────────────
    metrics = [
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        F1Score(name="f1_score"),
        tf.keras.metrics.AUC(name="auc"),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=metrics,
    )

    return model


def unfreeze_model(model: tf.keras.Model, learning_rate: float = 1e-5):
    """
    Unfreeze the base model for fine-tuning with a lower learning rate.
    Call this after initial warm-up training.
    """
    # Unfreeze all layers
    model.get_layer("efficientnetb0").trainable = True

    # Re-compile with smaller LR
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=model.loss,
        metrics=model.compiled_metrics._metrics,
    )
    print(f"[Model] Base model unfrozen. Fine-tuning LR = {learning_rate}")
    return model
