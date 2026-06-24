"""Train the Cancer Detection CNN and save as .h5."""

import argparse
from pathlib import Path

from src.model import build_cnn_model
from src.preprocess import get_data_generators

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "cancer_model.h5"


def train(
    data_dir: str = str(DEFAULT_DATA_DIR),
    model_path: str = str(DEFAULT_MODEL_PATH),
    epochs: int = 15,
    validation_split: float = 0.2,
):
    print("Loading data with augmentation...")
    train_ds, val_ds = get_data_generators(data_dir, validation_split)

    print("Building CNN...")
    model = build_cnn_model()
    model.summary()

    print(f"\nTraining for {epochs} epochs...")
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print(f"\nModel saved: {model_path.resolve()}")

    val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Train Cancer Detection CNN")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--validation-split", type=float, default=0.2)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        model_path=args.model_path,
        epochs=args.epochs,
        validation_split=args.validation_split,
    )


if __name__ == "__main__":
    main()
