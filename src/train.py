"""Training script for crop disease classification."""

from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

from dataset import load_datasets
from model import build_model


def main() -> None:
    train_dataset, validation_dataset, class_names, _ = load_datasets(data_dir="data/raw")

    num_classes = len(class_names)
    model = build_model(num_classes)

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(models_dir / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=10,
        callbacks=callbacks,
    )

    print("Training history:")
    for metric_name, values in history.history.items():
        print(f"{metric_name}: {values}")

    accuracy = history.history["accuracy"]
    val_accuracy = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs = range(1, len(accuracy) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, accuracy, label="Training Accuracy")
    axes[0].plot(epochs, val_accuracy, label="Validation Accuracy")
    axes[0].set_title("Accuracy vs Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs, loss, label="Training Loss")
    axes[1].plot(epochs, val_loss, label="Validation Loss")
    axes[1].set_title("Loss vs Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(models_dir / "training_curves.png")
    plt.close(fig)

    model.save(models_dir / "final_model.keras")


if __name__ == "__main__":
    main()
