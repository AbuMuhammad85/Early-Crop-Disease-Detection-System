from __future__ import annotations

import html
import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from disease_info import get_disease_recommendation
from model import load_trained_model
from predict import DEFAULT_IMAGE_SIZE, _load_class_names


TRANSLATIONS = {
    "English": {
        "page_title": "Crop Disease Detection",
        "language": "Language",
        "hero_title": "Crop Disease Detection Dashboard",
        "hero_subtitle": "Upload a clear leaf image to detect the most likely crop disease and review treatment guidance instantly.",
        "sidebar_title": "How to use",
        "sidebar_intro": "This app analyzes a crop leaf image and returns the most likely class with care recommendations.",
        "sidebar_step_1": "Choose your preferred language.",
        "sidebar_step_2": "Upload a clear JPG, JPEG, or PNG leaf image.",
        "sidebar_step_3": "Review the prediction confidence and treatment guidance.",
        "sidebar_note": "Use this as decision support. Severe cases should still be confirmed by an agronomist or extension worker.",
        "upload_section": "Upload image",
        "upload_image": "Upload a crop leaf image",
        "upload_help": "Accepted formats: JPG, JPEG, PNG.",
        "uploaded_preview": "Uploaded image",
        "prediction_header": "Prediction summary",
        "prediction_status": "Assessment",
        "healthy_status": "Healthy",
        "disease_status": "Possible disease detected",
        "top_match": "Top match",
        "disease_name": "Disease name",
        "confidence": "Confidence",
        "confidence_note": "Higher confidence means the model is more certain about this classification.",
        "symptoms": "Symptoms",
        "treatment": "Treatment",
        "prevention": "Prevention",
        "recommended_pesticide": "Recommended pesticide",
        "other_likely_classes": "Other likely classes",
        "waiting_message": "Upload an image to begin analysis.",
        "error_invalid_image": "The uploaded file could not be processed as an image.",
        "image_section": "Leaf preview",
        "result_section": "Primary result",
        "secondary_matches": "Alternative matches",
        "footer_note": "Model outputs are probabilistic and should be validated against field observations.",
        "language_options": {"English": "English", "Hausa": "Hausa"}
    },
    "Hausa": {
        "page_title": "Gano Cutar Shuka",
        "language": "Harshe",
        "hero_title": "Allon Gano Cutar Shuka",
        "hero_subtitle": "Loda hoto mai kyau na ganyen amfanin gona domin gano cutar da ta fi yiwuwa tare da shawarwarin kulawa nan take.",
        "sidebar_title": "Yadda ake amfani",
        "sidebar_intro": "Wannan manhaja tana nazarin hoton ganyen shuka sannan tana nuna cutar da ta fi yiwuwa tare da shawarwarin kulawa.",
        "sidebar_step_1": "Zaabi harshen da kake so.",
        "sidebar_step_2": "Loda hoton ganye mai kyau na JPG, JPEG, ko PNG.",
        "sidebar_step_3": "Duba tabbacin hasashe da shawarar magani.",
        "sidebar_note": "Wannan taimakon yanke shawara ne kawai. Idan cutar ta yi tsanani, a nemi masani kan noma ko jami'in fadakarwa.",
        "upload_section": "Shigar da hoto",
        "upload_image": "Loda hoton ganyen amfanin gona",
        "upload_help": "Ana karbar fayil JPG, JPEG, ko PNG.",
        "uploaded_preview": "Hoton da aka loda",
        "prediction_header": "Takaitaccen sakamako",
        "prediction_status": "Tantancewa",
        "healthy_status": "Lafiya lau",
        "disease_status": "An gano yiwuwar cuta",
        "top_match": "Wanda ya fi dacewa",
        "disease_name": "Sunan cuta",
        "confidence": "Matsayin tabbaci",
        "confidence_note": "Idan tabbaci ya fi yawa, hakan na nuna samfurin ya fi yarda da wannan rarrabawar.",
        "symptoms": "Alamu",
        "treatment": "Magani",
        "prevention": "Rigakafi",
        "recommended_pesticide": "Maganin feshi da aka shawarta",
        "other_likely_classes": "Sauran yiwuwar nau'o'i",
        "waiting_message": "Loda hoto domin fara nazari.",
        "error_invalid_image": "Ba a iya sarrafa fayil din da aka loda a matsayin hoto ba.",
        "image_section": "Duba hoton ganye",
        "result_section": "Babban sakamako",
        "secondary_matches": "Sauran masu yiwuwa",
        "footer_note": "Sakamakon samfurin na yiwuwar lissafi ne, don haka a kwatanta shi da abin da aka gani a gonar.",
        "language_options": {"English": "Turanci", "Hausa": "Hausa"}
    }
}


@st.cache_resource
def load_prediction_assets() -> tuple[tf.keras.Model, list[str]]:
    model = load_trained_model(str(PROJECT_ROOT / "models" / "best_model.keras"), compile_model=False)
    class_names = _load_class_names(models_dir=PROJECT_ROOT / "models")
    return model, class_names


def predict_uploaded_image(
    image: Image.Image,
    model: tf.keras.Model,
    class_names: list[str],
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    image = image.convert("RGB").resize(image_size)
    image_array = tf.keras.utils.img_to_array(image)
    image_batch = np.expand_dims(image_array, axis=0)
    predictions = model.predict(image_batch, verbose=0)
    top_indices = np.argsort(predictions[0])[::-1][: min(top_k, len(class_names))]
    return [
        (class_names[int(index)], float(predictions[0][int(index)]))
        for index in top_indices
    ]


def render_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(230, 244, 234, 0.95), transparent 38%),
                linear-gradient(180deg, #f8f5ed 0%, #eef4ea 100%);
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }
        .hero-panel {
            background: linear-gradient(135deg, #173f35 0%, #2c6a55 100%);
            color: #f5f1e8;
            border-radius: 22px;
            padding: 2rem 2.2rem;
            box-shadow: 0 20px 45px rgba(23, 63, 53, 0.18);
            margin-bottom: 1.4rem;
        }
        .hero-title {
            font-size: 2.2rem;
            font-weight: 700;
            line-height: 1.1;
            margin: 0 0 0.65rem 0;
        }
        .hero-copy {
            font-size: 1rem;
            line-height: 1.65;
            max-width: 760px;
            margin: 0;
            color: rgba(245, 241, 232, 0.92);
        }
        .panel-card {
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid rgba(23, 63, 53, 0.08);
            border-radius: 18px;
            padding: 1.1rem 1.15rem;
            box-shadow: 0 12px 24px rgba(28, 44, 34, 0.06);
            margin-bottom: 1rem;
        }
        .panel-label {
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.76rem;
            font-weight: 700;
            color: #567567;
            margin-bottom: 0.55rem;
        }
        .result-name {
            font-size: 1.55rem;
            font-weight: 700;
            color: #173f35;
            margin-bottom: 0.2rem;
        }
        .result-status {
            display: inline-block;
            border-radius: 999px;
            padding: 0.3rem 0.7rem;
            background: #e4efe8;
            color: #173f35;
            font-size: 0.82rem;
            font-weight: 700;
            margin-bottom: 0.8rem;
        }
        .detail-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #23473d;
            margin-bottom: 0.35rem;
        }
        .detail-copy {
            color: #33433d;
            line-height: 1.6;
            font-size: 0.96rem;
        }
        .match-row {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            border-bottom: 1px solid rgba(23, 63, 53, 0.08);
            padding: 0.7rem 0;
        }
        .match-row:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }
        .match-name {
            color: #173f35;
            font-weight: 600;
        }
        .match-score {
            color: #6a6f63;
            font-weight: 700;
            white-space: nowrap;
        }
        .footer-note {
            font-size: 0.9rem;
            color: #55645e;
            margin-top: 0.6rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(text: dict[str, str]) -> None:
    st.markdown(
        f"""
        <section class="hero-panel">
            <div class="hero-title">{html.escape(text['hero_title'])}</div>
            <p class="hero-copy">{html.escape(text['hero_subtitle'])}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_detail_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="detail-title">{html.escape(title)}</div>
            <div class="detail-copy">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Crop Disease Detection", page_icon=":herb:", layout="wide")
    current_language = st.session_state.get("language", "English")
    text = TRANSLATIONS[current_language]
    language_labels = text["language_options"]
    label_to_language = {label: key for key, label in language_labels.items()}

    render_styles()

    with st.sidebar:
        selected_label = st.radio(
            text["language"],
            options=list(language_labels.values()),
            index=list(language_labels.keys()).index(current_language),
        )
        language = label_to_language[selected_label]
        st.session_state["language"] = language
        text = TRANSLATIONS[language]

        st.markdown(f"### {text['sidebar_title']}")
        st.write(text["sidebar_intro"])
        st.markdown(
            f"- {text['sidebar_step_1']}\n"
            f"- {text['sidebar_step_2']}\n"
            f"- {text['sidebar_step_3']}"
        )
        st.info(text["sidebar_note"])

    render_hero(text)

    st.markdown(f"### {text['upload_section']}")
    uploaded_file = st.file_uploader(
        text["upload_image"],
        type=["jpg", "jpeg", "png"],
        help=text["upload_help"],
    )

    if uploaded_file is None:
        st.info(text["waiting_message"])
        st.caption(text["footer_note"])
        return

    try:
        image = Image.open(io.BytesIO(uploaded_file.getvalue()))
    except Exception:
        st.error(text["error_invalid_image"])
        return

    model, class_names = load_prediction_assets()
    predictions = predict_uploaded_image(image=image, model=model, class_names=class_names)
    predicted_class, confidence = predictions[0]
    recommendation = get_disease_recommendation(predicted_class, language=language)
    status_text = text["healthy_status"] if "healthy" in predicted_class.lower() else text["disease_status"]

    left_column, right_column = st.columns([1.02, 0.98], gap="large")

    with left_column:
        st.markdown(f"### {text['image_section']}")
        st.image(image, caption=text["uploaded_preview"], use_container_width=True)

    with right_column:
        st.markdown(f"### {text['result_section']}")
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-label">{html.escape(text['prediction_header'])}</div>
                <div class="result-status">{html.escape(status_text)}</div>
                <div class="result-name">{html.escape(recommendation.disease_name)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_left, metric_right = st.columns(2)
        with metric_left:
            st.metric(text["top_match"], recommendation.disease_name)
        with metric_right:
            st.metric(text["confidence"], f"{confidence:.2%}")

        st.progress(float(max(0.0, min(1.0, confidence))))
        st.caption(text["confidence_note"])

    detail_left, detail_right = st.columns(2, gap="large")
    with detail_left:
        render_detail_card(text["symptoms"], recommendation.symptoms)
        render_detail_card(text["treatment"], recommendation.treatment)
    with detail_right:
        render_detail_card(text["prevention"], recommendation.prevention)
        render_detail_card(text["recommended_pesticide"], recommendation.recommended_pesticide)

    if len(predictions) > 1:
        st.markdown(f"### {text['secondary_matches']}")
        match_rows: list[str] = []
        for class_name, probability in predictions[1:]:
            localized_name = get_disease_recommendation(class_name, language=language).disease_name
            match_rows.append(
                f'<div class="match-row"><span class="match-name">{html.escape(localized_name)}</span>'
                f'<span class="match-score">{probability:.2%}</span></div>'
            )
        st.markdown(
            f'<div class="panel-card">{"".join(match_rows)}</div>',
            unsafe_allow_html=True,
        )

    st.markdown(f'<div class="footer-note">{html.escape(text["footer_note"])}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()