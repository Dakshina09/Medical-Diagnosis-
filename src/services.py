"""Shared prediction/explanation service logic, used by both the FastAPI backend
(src/api/main.py) and the Streamlit app's in-process fallback (used when no separate API
server is reachable, e.g. on Streamlit Community Cloud).

Keeping this logic in one place means the API and the standalone Streamlit deployment
can never drift out of sync with each other.
"""
import pandas as pd

from src.config import (
    DIABETES_FEATURES,
    DIABETES_RAW_PATH,
    HEART_FEATURES,
    HEART_RAW_PATH,
)
from src.llm.explainer import generate_explanation
from src.llm.extractor import extract_features
from src.models.predict import predict_diabetes, predict_heart


def predict_heart_service(payload: dict) -> dict:
    result = predict_heart(payload)
    result["explanation"] = generate_explanation("heart", result)
    return result


def predict_diabetes_service(payload: dict) -> dict:
    result = predict_diabetes(payload)
    result["explanation"] = generate_explanation("diabetes", result)
    return result


def predict_nl_service(dataset: str, text: str) -> dict:
    """Free text -> LLM extraction -> ML prediction -> LLM explanation.

    Raises ValueError if extraction fails (e.g. missing ANTHROPIC_API_KEY) so callers
    can surface a clean error message.
    """
    extraction = extract_features(dataset, text)

    features = HEART_FEATURES if dataset == "heart" else DIABETES_FEATURES
    raw_path = HEART_RAW_PATH if dataset == "heart" else DIABETES_RAW_PATH
    raw_df = pd.read_csv(raw_path)

    values = dict(extraction.values)
    defaults_used = []
    for f in features:
        if f not in values or values[f] is None:
            values[f] = float(raw_df[f].median())
            defaults_used.append(f)

    predict_fn = predict_heart if dataset == "heart" else predict_diabetes
    result = predict_fn(values)
    result["explanation"] = generate_explanation(dataset, result)
    result["extracted_values"] = values
    result["fields_filled_with_defaults"] = defaults_used
    return result
