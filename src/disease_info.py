import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DiseaseRecommendation:
    disease_name: str
    symptoms: str
    treatment: str
    prevention: str
    recommended_pesticide: str


DATA_FILE = Path(__file__).with_name("disease_info.json")


def _humanize_class_name(class_name: str) -> str:
    return class_name.replace("___", " ").replace("__", " ").replace("_", " ").strip()


def _build_recommendation(details: dict[str, str]) -> DiseaseRecommendation:
    return DiseaseRecommendation(
        disease_name=details["disease_name"],
        symptoms=details["symptoms"],
        treatment=details["treatment"],
        prevention=details["prevention"],
        recommended_pesticide=details["recommended_pesticide"],
    )


def _fallback_recommendation(class_name: str, language: str) -> DiseaseRecommendation:
    humanized_name = _humanize_class_name(class_name)
    if language == "Hausa":
        return DiseaseRecommendation(
            disease_name=humanized_name,
            symptoms="Ba a samu bayanin alamu ba.",
            treatment="Ba a samu bayanin magani ba.",
            prevention="Ba a samu bayanin rigakafi ba.",
            recommended_pesticide="Ba a samu bayanin maganin feshi ba.",
        )

    return DiseaseRecommendation(
        disease_name=humanized_name,
        symptoms="Information not available.",
        treatment="Information not available.",
        prevention="Information not available.",
        recommended_pesticide="Information not available.",
    )


def _load_recommendations() -> dict[str, dict[str, object]]:
    with DATA_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


DISEASE_RECOMMENDATIONS = _load_recommendations()


def get_disease_recommendation(class_name: str, language: str = "English") -> DiseaseRecommendation:
    details = DISEASE_RECOMMENDATIONS.get(class_name)
    if details is None:
        return _fallback_recommendation(class_name, language)

    if language == "Hausa":
        translations = details.get("translations", {})
        hausa_details = translations.get("Hausa") if isinstance(translations, dict) else None
        if isinstance(hausa_details, dict):
            return _build_recommendation(hausa_details)

    return _build_recommendation(details)