# Early-Crop-Disease-Detection-System

A Python deep learning project for crop disease image classification.

## Project Structure

```text
Early-Crop-Disease-Detection-System/
|-- data/
|   `-- raw/
|-- src/
|   |-- dataset.py
|   `-- train.py
|-- requirements.txt
`-- README.md
```

## Quick Start

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   The current workspace is verified with Python 3.13 and TensorFlow 2.21.0.

2. Run training script:

   ```bash
   python src/train.py
   ```

3. Run prediction with disease recommendations:

   ```bash
   python src/predict.py test_images/sample.jpg
   ```

   The prediction script prints the top disease name, confidence, symptoms, treatment, prevention, and recommended pesticide.

4. Run the Streamlit app:

   ```bash
   streamlit run app.py
   ```

   The app includes a language switcher at the top with English and Hausa interface text.

## Streamlit Community Cloud Deployment

If you deploy this app on Streamlit Community Cloud, set the app's Python version to 3.12 or 3.13 in Advanced settings.

TensorFlow 2.21.0 does not provide wheels for Python 3.14, so Community Cloud builds will fail if the app is configured to use Python 3.14. The dependency set in [requirements.txt](requirements.txt) also expects a Streamlit release that supports Protobuf 6, which is required by TensorFlow 2.21.0.

## Recommendation Data

The disease recommendation content is stored in [src/disease_info.json](src/disease_info.json) so you can update symptoms, treatment, prevention, and pesticide guidance without editing Python code.
