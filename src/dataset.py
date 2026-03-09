from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


@dataclass(frozen=True)
class DatasetBundle:
	train_dataset: tf.data.Dataset
	validation_dataset: tf.data.Dataset
	test_dataset: tf.data.Dataset
	class_names: list[str]
	class_weight: dict[int, float]
	train_distribution: dict[str, int]
	validation_distribution: dict[str, int]
	test_distribution: dict[str, int]


def _resolve_data_dir(data_dir: str | Path) -> Path:
	data_path = Path(data_dir)
	if not data_path.is_absolute():
		data_path = PROJECT_ROOT / data_path
	if not data_path.exists():
		raise FileNotFoundError(f"Dataset directory not found: {data_path}")
	return data_path


def _discover_samples(data_path: Path) -> tuple[list[str], np.ndarray, list[str]]:
	class_dirs = sorted([folder for folder in data_path.iterdir() if folder.is_dir()])
	if not class_dirs:
		raise ValueError(f"No class directories found in dataset root: {data_path}")

	class_names = [folder.name for folder in class_dirs]
	file_paths: list[str] = []
	labels: list[int] = []

	for class_index, class_dir in enumerate(class_dirs):
		class_file_count = 0
		for image_path in sorted(class_dir.rglob("*")):
			if image_path.is_file() and image_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
				file_paths.append(str(image_path))
				labels.append(class_index)
				class_file_count += 1
		if class_file_count == 0:
			raise ValueError(f"Class '{class_dir.name}' contains no supported image files")

	if not file_paths:
		raise ValueError(f"No supported image files found in dataset root: {data_path}")

	return file_paths, np.asarray(labels, dtype=np.int32), class_names


def _create_distribution(labels: np.ndarray, class_names: list[str]) -> dict[str, int]:
	label_counts = Counter(labels.tolist())
	return {class_names[index]: int(label_counts.get(index, 0)) for index in range(len(class_names))}


def _load_and_resize_image(file_path: tf.Tensor, label: tf.Tensor, image_size: tuple[int, int]):
	image_bytes = tf.io.read_file(file_path)
	image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
	image = tf.image.resize(image, image_size, antialias=True)
	image = tf.cast(image, tf.float32)
	image = tf.ensure_shape(image, (image_size[0], image_size[1], 3))
	return image, label


def _build_dataset(
	file_paths: list[str],
	labels: np.ndarray,
	image_size: tuple[int, int],
	batch_size: int,
	seed: int,
	shuffle: bool,
	augmentation_layer: tf.keras.Sequential | None = None,
) -> tf.data.Dataset:
	if not file_paths:
		raise ValueError("Cannot build a dataset from an empty split")

	dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
	if shuffle:
		dataset = dataset.shuffle(
			buffer_size=len(file_paths),
			seed=seed,
			reshuffle_each_iteration=True,
		)

	autotune = tf.data.AUTOTUNE
	dataset = dataset.map(
		lambda path, label: _load_and_resize_image(path, label, image_size),
		num_parallel_calls=autotune,
	)
	dataset = dataset.batch(batch_size)

	if augmentation_layer is not None:
		dataset = dataset.map(
			lambda images, batch_labels: (augmentation_layer(images, training=True), batch_labels),
			num_parallel_calls=autotune,
		)

	return dataset.prefetch(buffer_size=autotune)


def load_datasets(
	data_dir: str | Path = DEFAULT_DATA_DIR,
	image_size: tuple[int, int] = (224, 224),
	batch_size: int = 32,
	validation_split: float = 0.15,
	test_split: float = 0.1,
	seed: int = 42,
) -> DatasetBundle:
	"""Create stratified train, validation, and test datasets from the image directory."""
	if validation_split <= 0 or test_split <= 0:
		raise ValueError("validation_split and test_split must both be greater than 0")
	if validation_split + test_split >= 1:
		raise ValueError("validation_split + test_split must be less than 1")

	data_path = _resolve_data_dir(data_dir)
	file_paths, labels, class_names = _discover_samples(data_path)

	train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
		file_paths,
		labels,
		test_size=test_split,
		stratify=labels,
		random_state=seed,
	)

	validation_ratio_within_train = validation_split / (1 - test_split)
	train_paths, validation_paths, train_labels, validation_labels = train_test_split(
		train_val_paths,
		train_val_labels,
		test_size=validation_ratio_within_train,
		stratify=train_val_labels,
		random_state=seed,
	)

	augmentation_layer = tf.keras.Sequential(
		[
			tf.keras.layers.RandomFlip("horizontal_and_vertical"),
			tf.keras.layers.RandomRotation(0.12),
			tf.keras.layers.RandomZoom(0.15),
			tf.keras.layers.RandomContrast(0.15),
			tf.keras.layers.RandomTranslation(0.05, 0.05),
		],
		name="data_augmentation",
	)

	train_dataset = _build_dataset(
		file_paths=train_paths,
		labels=train_labels,
		image_size=image_size,
		batch_size=batch_size,
		seed=seed,
		shuffle=True,
		augmentation_layer=augmentation_layer,
	)
	validation_dataset = _build_dataset(
		file_paths=validation_paths,
		labels=validation_labels,
		image_size=image_size,
		batch_size=batch_size,
		seed=seed,
		shuffle=False,
	)
	test_dataset = _build_dataset(
		file_paths=test_paths,
		labels=test_labels,
		image_size=image_size,
		batch_size=batch_size,
		seed=seed,
		shuffle=False,
	)

	class_weight_values = compute_class_weight(
		class_weight="balanced",
		classes=np.arange(len(class_names)),
		y=train_labels,
	)
	class_weight = {
		int(class_index): float(weight)
		for class_index, weight in enumerate(class_weight_values)
	}

	return DatasetBundle(
		train_dataset=train_dataset,
		validation_dataset=validation_dataset,
		test_dataset=test_dataset,
		class_names=class_names,
		class_weight=class_weight,
		train_distribution=_create_distribution(train_labels, class_names),
		validation_distribution=_create_distribution(validation_labels, class_names),
		test_distribution=_create_distribution(test_labels, class_names),
	)

