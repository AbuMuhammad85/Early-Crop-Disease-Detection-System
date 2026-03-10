import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from disease_info import get_disease_recommendation
from model import load_trained_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_IMAGE_SIZE = (224, 224)


def _load_class_names(models_dir: str | Path = DEFAULT_MODELS_DIR, data_dir: str | Path = DEFAULT_DATA_DIR) -> list[str]:
	models_path = Path(models_dir)
	class_names_path = models_path / "class_names.json"
	if class_names_path.exists():
		with class_names_path.open("r", encoding="utf-8") as file:
			return json.load(file)

	data_path = Path(data_dir)
	if not data_path.is_absolute():
		data_path = PROJECT_ROOT / data_path
	return sorted([folder.name for folder in data_path.iterdir() if folder.is_dir()])


def _prepare_image(image_path: Path, image_size: tuple[int, int]) -> np.ndarray:
	image = tf.keras.utils.load_img(image_path, target_size=image_size)
	image_array = tf.keras.utils.img_to_array(image)
	return np.expand_dims(image_array, axis=0)


def predict_image(
	image_path: str | Path,
	model: tf.keras.Model,
	class_names: list[str],
	top_k: int = 3,
	image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> list[tuple[str, float]]:
	"""Predict the most likely classes for a single crop leaf image."""
	image_path = Path(image_path)
	if not image_path.exists():
		raise FileNotFoundError(f"Image file not found: {image_path}")

	num_outputs = int(model.output_shape[-1])
	if len(class_names) != num_outputs:
		raise ValueError(
			f"Saved class names ({len(class_names)}) do not match model outputs ({num_outputs})"
		)

	image_batch = _prepare_image(image_path, image_size)

	predictions = model.predict(image_batch, verbose=0)
	top_indices = np.argsort(predictions[0])[::-1][: min(top_k, len(class_names))]
	top_predictions = [
		(class_names[int(index)], float(predictions[0][int(index)]))
		for index in top_indices
	]

	return top_predictions


def _print_prediction_details(image_path: str | Path, class_name: str, probability: float) -> None:
	recommendation = get_disease_recommendation(class_name)
	print(f"Results for {image_path}")
	print(f"Disease Name: {recommendation.disease_name}")
	print(f"Confidence: {probability:.2%}")
	print(f"Symptoms: {recommendation.symptoms}")
	print(f"Treatment: {recommendation.treatment}")
	print(f"Prevention: {recommendation.prevention}")
	print(f"Recommended Pesticide: {recommendation.recommended_pesticide}")
	print()


def main() -> None:
	parser = argparse.ArgumentParser(description="Predict crop disease from an image.")
	parser.add_argument("image_paths", nargs="+", help="One or more input image paths")
	parser.add_argument("--model-path", default=str(DEFAULT_MODELS_DIR / "best_model.keras"))
	parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
	parser.add_argument("--top-k", type=int, default=3)
	parser.add_argument("--image-size", type=int, default=224)
	args = parser.parse_args()

	model_path = Path(args.model_path)
	if not model_path.exists():
		raise FileNotFoundError(f"Model file not found: {model_path}")

	model = load_trained_model(str(model_path), compile_model=False)
	class_names = _load_class_names(models_dir=args.models_dir)

	for image_path in args.image_paths:
		predictions = predict_image(
			image_path=image_path,
			model=model,
			class_names=class_names,
			top_k=args.top_k,
			image_size=(args.image_size, args.image_size),
		)
		top_class_name, top_probability = predictions[0]
		_print_prediction_details(image_path, top_class_name, top_probability)

		if len(predictions) > 1:
			print("Other likely classes:")
			for rank, (class_name, probability) in enumerate(predictions[1:], start=2):
				print(f"{rank}. {class_name}: {probability:.4f}")
			print()


if __name__ == "__main__":
	main()

