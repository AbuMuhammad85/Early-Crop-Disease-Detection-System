from pathlib import Path
import argparse

import numpy as np
import tensorflow as tf


def _load_class_names(data_dir: str = "data/raw") -> list[str]:
	data_path = Path(data_dir)
	return sorted([folder.name for folder in data_path.iterdir() if folder.is_dir()])


def predict_image(image_path: str) -> tuple[str, float]:
	"""Load model and predict crop disease class for a single image."""
	model = tf.keras.models.load_model("models/best_model.keras")
	class_names = _load_class_names("data/raw")

	image = tf.keras.utils.load_img(image_path, target_size=(224, 224))
	image_array = tf.keras.utils.img_to_array(image)
	image_array = image_array / 255.0
	image_batch = np.expand_dims(image_array, axis=0)

	predictions = model.predict(image_batch, verbose=0)
	predicted_index = int(np.argmax(predictions[0]))
	confidence = float(predictions[0][predicted_index])
	predicted_class = class_names[predicted_index]

	print(f"Predicted class: {predicted_class}")
	print(f"Prediction confidence: {confidence:.4f}")

	return predicted_class, confidence


def main() -> None:
	parser = argparse.ArgumentParser(description="Predict crop disease from an image.")
	parser.add_argument("image_path", help="Path to the input image file")
	args = parser.parse_args()
	predict_image(args.image_path)


if __name__ == "__main__":
	main()

