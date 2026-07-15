"""Single-instance prediction interface: takes a dict of raw feature values, applies the
same imputation/scaling used in training, runs the model, and returns a structured result
with SHAP-based explanation. Used by both the FastAPI layer and the LLM explanation layer.
"""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DIABETES_FEATURES,
    DIABETES_ZERO_AS_MISSING,
    HEART_FEATURES,
    MODELS_DIR,
)
from src.explainability.shap_explainer import explain_instance


@lru_cache(maxsize=None)
def _load_artifacts(name: str):
    model = joblib.load(MODELS_DIR / f"{name}_model.joblib")
    scaler = joblib.load(MODELS_DIR / f"{name}_scaler.joblib")
    imputer = None
    imputer_path = MODELS_DIR / f"{name}_imputer.joblib"
    if imputer_path.exists():
        imputer = joblib.load(imputer_path)
    return model, scaler, imputer


def _predict(name: str, features: list[str], raw_values: dict) -> dict:
    model, scaler, imputer = _load_artifacts(name)

    row = pd.DataFrame([{f: raw_values[f] for f in features}])

    if name == "diabetes" and imputer is not None:
        cols = [c for c in DIABETES_ZERO_AS_MISSING if c in row.columns]
        row[cols] = row[cols].replace(0, np.nan)
        row[cols] = imputer.transform(row[cols])

    scaled_row = pd.DataFrame(scaler.transform(row), columns=features)

    proba = float(model.predict_proba(scaled_row)[0, 1])
    prediction = int(proba >= 0.5)
    top_features = explain_instance(name, features, scaled_row)

    return {
        "prediction": prediction,
        "risk_probability": round(proba, 4),
        "risk_label": "high risk" if prediction == 1 else "low risk",
        "top_factors": top_features,
        "model_used": type(model).__name__,
    }


def predict_heart(raw_values: dict) -> dict:
    return _predict("heart", HEART_FEATURES, raw_values)


def predict_diabetes(raw_values: dict) -> dict:
    return _predict("diabetes", DIABETES_FEATURES, raw_values)


if __name__ == "__main__":
    # Quick smoke test with a plausible patient.
    sample_heart = {
        "age": 58, "sex": 1, "cp": 0, "trestbps": 145, "chol": 250, "fbs": 0,
        "restecg": 1, "thalach": 130, "exang": 1, "oldpeak": 2.3, "slope": 1,
        "ca": 1, "thal": 3,
    }
    print("Heart:", predict_heart(sample_heart))

    sample_diabetes = {
        "Pregnancies": 4, "Glucose": 150, "BloodPressure": 80, "SkinThickness": 30,
        "Insulin": 100, "BMI": 33.5, "DiabetesPedigreeFunction": 0.6, "Age": 45,
    }
    print("Diabetes:", predict_diabetes(sample_diabetes))
