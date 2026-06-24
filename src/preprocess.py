"""Data loading, normalization, and augmentation."""

from pathlib import Path

import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["benign", "malignant"]


def get_data_generators(data_dir: str, validation_split: float = 0.2):
    """
    Load images from:
        data_dir/benign/
        data_dir/malignant/
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_path.resolve()}\n"
            "Create subfolders: benign/ and malignant/"
        )

    rescale = tf.keras.layers.Rescaling(1.0 / 255)

    train_augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
            rescale,
        ]
    )

    val_preprocess = tf.keras.Sequential([rescale])

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=42,
        validation_split=validation_split,
        subset="training",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=False,
        seed=42,
        validation_split=validation_split,
        subset="validation",
    )

    train_ds = train_ds.map(
        lambda x, y: (train_augment(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    val_ds = val_ds.map(
        lambda x, y: (val_preprocess(x, training=False), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    return (
        train_ds.prefetch(tf.data.AUTOTUNE),
        val_ds.prefetch(tf.data.AUTOTUNE),
    )
