from dataclasses import dataclass

import tensorflow as tf


@dataclass(frozen=True)
class ModelBundle:
	model: tf.keras.Model
	base_model: tf.keras.Model


@tf.keras.utils.register_keras_serializable(package="crop_disease")
class SparseCategoricalCrossentropyWithLabelSmoothing(tf.keras.losses.Loss):
	def __init__(
		self,
		num_classes: int,
		label_smoothing: float,
		reduction: str = "sum_over_batch_size",
		name: str = "sparse_categorical_crossentropy_with_label_smoothing",
	):
		super().__init__(reduction=reduction, name=name)
		self.num_classes = int(num_classes)
		self.label_smoothing = float(label_smoothing)

	def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
		y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
		y_true = tf.one_hot(y_true, depth=self.num_classes)
		return tf.keras.losses.categorical_crossentropy(
			y_true,
			y_pred,
			label_smoothing=self.label_smoothing,
		)

	def get_config(self) -> dict[str, int | float | str]:
		return {
			**super().get_config(),
			"num_classes": self.num_classes,
			"label_smoothing": self.label_smoothing,
		}


def _build_loss(num_classes: int, label_smoothing: float):
	if label_smoothing <= 0:
		return tf.keras.losses.SparseCategoricalCrossentropy()

	return SparseCategoricalCrossentropyWithLabelSmoothing(
		num_classes=num_classes,
		label_smoothing=label_smoothing,
	)


def _compile_model(
	model: tf.keras.Model,
	num_classes: int,
	learning_rate: float,
	label_smoothing: float,
) -> None:
	top_k = min(3, num_classes)
	model.compile(
		optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
		loss=_build_loss(num_classes=num_classes, label_smoothing=label_smoothing),
		metrics=[
			tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
			tf.keras.metrics.SparseTopKCategoricalAccuracy(k=top_k, name=f"top_{top_k}_accuracy"),
		],
	)


def build_model(
	num_classes: int,
	input_shape: tuple[int, int, int] = (224, 224, 3),
	dense_units: int = 256,
	dropout_rate: float = 0.35,
	learning_rate: float = 1e-3,
	label_smoothing: float = 0.1,
) -> ModelBundle:
	"""Build and compile a crop disease classifier using EfficientNetB0."""
	base_model = tf.keras.applications.EfficientNetB0(
		include_top=False,
		weights="imagenet",
		input_shape=input_shape,
	)
	base_model.trainable = False

	inputs = tf.keras.Input(shape=input_shape)
	x = base_model(inputs, training=False)
	x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
	x = tf.keras.layers.BatchNormalization(name="head_batch_norm")(x)
	x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout")(x)
	x = tf.keras.layers.Dense(dense_units, activation="swish", name="dense_projection")(x)
	x = tf.keras.layers.Dropout(dropout_rate / 2, name="projection_dropout")(x)
	outputs = tf.keras.layers.Dense(
		num_classes,
		activation="softmax",
		dtype="float32",
		name="predictions",
	)(x)

	model = tf.keras.Model(inputs=inputs, outputs=outputs, name="crop_disease_classifier")
	_compile_model(
		model=model,
		num_classes=num_classes,
		learning_rate=learning_rate,
		label_smoothing=label_smoothing,
	)
	return ModelBundle(model=model, base_model=base_model)


def enable_fine_tuning(
	model_bundle: ModelBundle,
	num_classes: int,
	fine_tune_at: int | None = None,
	learning_rate: float = 1e-5,
	label_smoothing: float = 0.05,
) -> tf.keras.Model:
	"""Unfreeze the top part of the backbone and recompile for low-rate fine-tuning."""
	base_model = model_bundle.base_model
	base_model.trainable = True

	if fine_tune_at is None:
		fine_tune_at = int(len(base_model.layers) * 0.8)

	for layer in base_model.layers[:fine_tune_at]:
		layer.trainable = False

	for layer in base_model.layers:
		if isinstance(layer, tf.keras.layers.BatchNormalization):
			layer.trainable = False

	_compile_model(
		model=model_bundle.model,
		num_classes=num_classes,
		learning_rate=learning_rate,
		label_smoothing=label_smoothing,
	)
	return model_bundle.model


def load_trained_model(
	model_path: str,
	compile_model: bool = False,
	num_classes: int | None = None,
	learning_rate: float = 1e-3,
	label_smoothing: float = 0.0,
) -> tf.keras.Model:
	"""Load a trained model safely, including older checkpoints with unserializable losses."""
	model = tf.keras.models.load_model(model_path, compile=False)

	if compile_model:
		resolved_num_classes = num_classes or int(model.output_shape[-1])
		_compile_model(
			model=model,
			num_classes=resolved_num_classes,
			learning_rate=learning_rate,
			label_smoothing=label_smoothing,
		)

	return model

