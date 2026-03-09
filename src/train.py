"""Training script for crop disease classification."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from dataset import DatasetBundle, load_datasets
from model import build_model, enable_fine_tuning, load_trained_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the crop disease classifier.")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "models"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.10)
    parser.add_argument("--feature-extraction-epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=6)
    parser.add_argument("--fine-tune-at", type=int, default=180)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--dropout-rate", type=float, default=0.35)
    parser.add_argument("--dense-units", type=int, default=256)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _write_json(file_path: Path, payload: dict | list) -> None:
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def _configure_runtime(seed: int) -> None:
    tf.keras.utils.set_random_seed(seed)
    for device in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError:
            pass


def _build_callbacks(output_dir: Path) -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "training_log.csv"), append=False),
    ]


def _merge_histories(*histories: tf.keras.callbacks.History) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {}
    for history in histories:
        for metric_name, values in history.history.items():
            merged.setdefault(metric_name, []).extend(float(value) for value in values)
    return merged


def _plot_training_curves(history: dict[str, list[float]], output_dir: Path) -> None:
    accuracy_metric = next(
        (metric for metric in history if metric.endswith("accuracy") and not metric.startswith("val_")),
        "accuracy",
    )
    val_accuracy_metric = f"val_{accuracy_metric}"
    epochs = range(1, len(history.get("loss", [])) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if accuracy_metric in history and val_accuracy_metric in history:
        axes[0].plot(epochs, history[accuracy_metric], label=f"Train {accuracy_metric}")
        axes[0].plot(epochs, history[val_accuracy_metric], label=f"Validation {accuracy_metric}")
        axes[0].set_title("Accuracy vs Epoch")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()

    axes[1].plot(epochs, history["loss"], label="Training Loss")
    axes[1].plot(epochs, history["val_loss"], label="Validation Loss")
    axes[1].set_title("Loss vs Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png")
    plt.close(fig)


def _plot_confusion_matrix(confusion: np.ndarray, class_names: list[str], output_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(12, 10))
    image = axis.imshow(confusion, cmap="Blues")
    axis.figure.colorbar(image, ax=axis)
    axis.set_xticks(np.arange(len(class_names)))
    axis.set_yticks(np.arange(len(class_names)))
    axis.set_xticklabels(class_names, rotation=90)
    axis.set_yticklabels(class_names)
    axis.set_title("Confusion Matrix")
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png")
    plt.close(fig)


def _collect_labels(dataset: tf.data.Dataset) -> np.ndarray:
    labels = [batch_labels.numpy() for _, batch_labels in dataset]
    return np.concatenate(labels, axis=0)


def _evaluate_and_save(
    model: tf.keras.Model,
    bundle: DatasetBundle,
    output_dir: Path,
) -> None:
    evaluation = model.evaluate(bundle.test_dataset, verbose=0, return_dict=True)
    probabilities = model.predict(bundle.test_dataset, verbose=0)
    true_labels = _collect_labels(bundle.test_dataset)
    predicted_labels = np.argmax(probabilities, axis=1)

    confusion = confusion_matrix(true_labels, predicted_labels)
    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=bundle.class_names,
        output_dict=True,
        zero_division=0,
    )

    _write_json(output_dir / "evaluation_metrics.json", {key: float(value) for key, value in evaluation.items()})
    _write_json(output_dir / "classification_report.json", report)
    _plot_confusion_matrix(confusion, bundle.class_names, output_dir)


def main() -> None:
    args = parse_args()
    _configure_runtime(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_datasets(
        data_dir=args.data_dir,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        test_split=args.test_split,
        seed=args.seed,
    )

    _write_json(output_dir / "class_names.json", bundle.class_names)
    _write_json(
        output_dir / "dataset_summary.json",
        {
            "train_distribution": bundle.train_distribution,
            "validation_distribution": bundle.validation_distribution,
            "test_distribution": bundle.test_distribution,
            "class_weight": bundle.class_weight,
        },
    )
    _write_json(output_dir / "training_config.json", vars(args))

    model_bundle = build_model(
        num_classes=len(bundle.class_names),
        input_shape=(args.image_size, args.image_size, 3),
        dense_units=args.dense_units,
        dropout_rate=args.dropout_rate,
        learning_rate=args.learning_rate,
        label_smoothing=args.label_smoothing,
    )
    model = model_bundle.model
    callbacks = _build_callbacks(output_dir)

    histories: list[tf.keras.callbacks.History] = []
    if args.feature_extraction_epochs > 0:
        histories.append(
            model.fit(
                bundle.train_dataset,
                validation_data=bundle.validation_dataset,
                epochs=args.feature_extraction_epochs,
                callbacks=callbacks,
                class_weight=bundle.class_weight,
                verbose=1,
            )
        )

    if args.fine_tune_epochs > 0:
        model = enable_fine_tuning(
            model_bundle=model_bundle,
            num_classes=len(bundle.class_names),
            fine_tune_at=args.fine_tune_at,
            learning_rate=args.fine_tune_learning_rate,
            label_smoothing=max(args.label_smoothing / 2, 0.0),
        )
        histories.append(
            model.fit(
                bundle.train_dataset,
                validation_data=bundle.validation_dataset,
                initial_epoch=args.feature_extraction_epochs,
                epochs=args.feature_extraction_epochs + args.fine_tune_epochs,
                callbacks=callbacks,
                class_weight=bundle.class_weight,
                verbose=1,
            )
        )

    if not histories:
        raise ValueError("At least one training phase must have a positive epoch count")

    merged_history = _merge_histories(*histories)
    _write_json(output_dir / "training_history.json", merged_history)
    _plot_training_curves(merged_history, output_dir)

    best_model_path = output_dir / "best_model.keras"
    final_learning_rate = args.fine_tune_learning_rate if args.fine_tune_epochs > 0 else args.learning_rate
    final_label_smoothing = max(args.label_smoothing / 2, 0.0) if args.fine_tune_epochs > 0 else args.label_smoothing
    best_model = load_trained_model(
        str(best_model_path),
        compile_model=True,
        num_classes=len(bundle.class_names),
        learning_rate=final_learning_rate,
        label_smoothing=final_label_smoothing,
    )
    best_model.save(output_dir / "final_model.keras")
    _evaluate_and_save(best_model, bundle, output_dir)


if __name__ == "__main__":
    main()
