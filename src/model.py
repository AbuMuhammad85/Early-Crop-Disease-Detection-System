import tensorflow as tf


def build_model(num_classes: int) -> tf.keras.Model:
	"""Build and compile a crop disease classification model using EfficientNetB0."""
	base_model = tf.keras.applications.EfficientNetB0(
		include_top=False,
		weights="imagenet",
		input_shape=(224, 224, 3),
	)
	base_model.trainable = False

	inputs = tf.keras.Input(shape=(224, 224, 3))
	x = base_model(inputs, training=False)
	x = tf.keras.layers.GlobalAveragePooling2D()(x)
	x = tf.keras.layers.BatchNormalization()(x)
	x = tf.keras.layers.Dense(256, activation="relu")(x)
	x = tf.keras.layers.Dropout(0.5)(x)
	outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

	model = tf.keras.Model(inputs=inputs, outputs=outputs)
	model.compile(
		optimizer=tf.keras.optimizers.Adam(),
		loss="sparse_categorical_crossentropy",
		metrics=["accuracy"],
	)

	return model

