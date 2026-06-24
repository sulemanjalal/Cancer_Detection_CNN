"""Evaluate model: accuracy and confusion matrix."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.preprocess import CLASS_NAMES, IMG_SIZE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "cancer_model.h5"
RESULTS_DIR = PROJECT_ROOT / "results"


def evaluate(
    data_dir: str = str(DEFAULT_DATA_DIR),
    model_path: str = str(DEFAULT_MODEL_PATH),
    validation_split: float = 0.2,
    save_plot: bool = True,
):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path.resolve()}\n"
            "Run: python -m src.train"
        )

    model = tf.keras.models.load_model(model_path)

    val_ds = tf.keras.utils.image_dataset_from_directory(
        Path(data_dir),
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=32,
        image_size=IMG_SIZE,
        shuffle=False,
        seed=42,
        validation_split=validation_split,
        subset="validation",
    )

    rescale = tf.keras.layers.Rescaling(1.0 / 255)
    val_ds = val_ds.map(
        lambda x, y: (rescale(x, training=False), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    y_true, y_probs = [], []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_probs.extend(preds.flatten())

    y_true = np.array(y_true, dtype=int)
    y_pred = (np.array(y_probs) >= 0.5).astype(int)
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print("\nConfusion Matrix:")
    print("                  Predicted")
    print("                  Benign  Malignant")
    print(f"Actual Benign     {cm[0][0]:6d}  {cm[0][1]:8d}")
    print(f"Actual Malignant  {cm[1][0]:6d}  {cm[1][1]:8d}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    if save_plot:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"],
            ylabel="Actual",
            xlabel="Predicted",
            title=f"Confusion Matrix (Accuracy: {accuracy * 100:.2f}%)",
        )
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )
        fig.tight_layout()
        plot_path = RESULTS_DIR / "confusion_matrix.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\nPlot saved: {plot_path.resolve()}")

    return accuracy, cm


def main():
    parser = argparse.ArgumentParser(description="Evaluate Cancer Detection CNN")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    evaluate(
        data_dir=args.data_dir,
        model_path=args.model_path,
        validation_split=args.validation_split,
        save_plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
