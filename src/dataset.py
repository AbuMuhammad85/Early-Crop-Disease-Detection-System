from pathlib import Path

import tensorflow as tf


def load_datasets(
	data_dir: str = "data/raw",
	image_size: tuple[int, int] = (224, 224),
	batch_size: int = 32,
	validation_split: float = 0.2,
	seed: int = 42,
):
	"""Load training and validation datasets from a directory of class subfolders.

	Args:
		data_dir: Path to dataset root where each subfolder is a class label.
		image_size: Target image size as (height, width).
		batch_size: Number of images per batch.
		validation_split: Fraction of data reserved for validation.
		seed: Random seed for deterministic train/validation split.

	Returns:
		A tuple of (train_dataset, validation_dataset, class_names, augmentation_layer).
	"""
	data_path = Path(data_dir)
	augmentation_layer = tf.keras.Sequential(
		[
			tf.keras.layers.RandomFlip("horizontal"),
			tf.keras.layers.RandomRotation(0.1),
			tf.keras.layers.RandomZoom(0.1),
			tf.keras.layers.RandomContrast(0.1),
		],
		name="data_augmentation",
	)

	train_dataset = tf.keras.utils.image_dataset_from_directory(
		data_path,
		validation_split=validation_split,
		subset="training",
		seed=seed,
		image_size=image_size,
		batch_size=batch_size,
	)

	validation_dataset = tf.keras.utils.image_dataset_from_directory(
		data_path,
		validation_split=validation_split,
		subset="validation",
		seed=seed,
		image_size=image_size,
		batch_size=batch_size,
	)

	class_names = train_dataset.class_names

	autotune = tf.data.AUTOTUNE

	def augment(images, labels):
		return augmentation_layer(images, training=True), labels

	train_dataset = train_dataset.map(augment, num_parallel_calls=autotune)
	train_dataset = train_dataset.prefetch(buffer_size=autotune)
	validation_dataset = validation_dataset.prefetch(buffer_size=autotune)

	return train_dataset, validation_dataset, class_names, augmentation_layer

