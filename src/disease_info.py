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


def _load_recommendations() -> dict[str, DiseaseRecommendation]:
    with DATA_FILE.open("r", encoding="utf-8") as file:
        raw_recommendations = json.load(file)

    return {
        class_name: DiseaseRecommendation(**details)
        for class_name, details in raw_recommendations.items()
    }


DISEASE_RECOMMENDATIONS = _load_recommendations()


def get_disease_recommendation(class_name: str) -> DiseaseRecommendation:
    return DISEASE_RECOMMENDATIONS.get(
        class_name,
        DiseaseRecommendation(
            disease_name=_humanize_class_name(class_name),
            symptoms="Information not available.",
            treatment="Information not available.",
            prevention="Information not available.",
            recommended_pesticide="Information not available.",
        ),
    )