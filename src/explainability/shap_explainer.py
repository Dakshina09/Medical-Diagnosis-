"""SHAP-based explainability.

Two uses:
  1. Run as a script -> generates global SHAP summary plots for both models (saved to
     reports/figures/).
  2. Import `explain_instance()` from the API / LLM layer -> get the top features driving
     a single prediction, used to build plain-language explanations.
"""
import logging

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src.config import (
    DATA_PROCESSED_DIR,
    DIABETES_FEATURES,
    FIGURES_DIR,
    HEART_FEATURES,
    MODELS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_EXPLAINER_CACHE = {}


def _get_explainer(name: str, features: list[str]):
    """Cache one SHAP explainer per model so the API doesn't rebuild it per-request."""
    if name not in _EXPLAINER_CACHE:
        model = joblib.load(MODELS_DIR / f"{name}_model.joblib")
        train_df = pd.read_csv(DATA_PROCESSED_DIR / f"{name}_train.csv")
        background = train_df[features].sample(min(100, len(train_df)), random_state=42)

        # TreeExplainer for tree models (fast, exact); KernelExplainer fallback otherwise.
        model_type = type(model).__name__
        if model_type in ("RandomForestClassifier", "XGBClassifier"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.Explainer(model.predict_proba, background)
        _EXPLAINER_CACHE[name] = explainer
    return _EXPLAINER_CACHE[name]


def explain_instance(name: str, features: list[str], row: pd.DataFrame, top_k: int = 5) -> list[dict]:
    """Return the top_k features (by |SHAP value|) driving the prediction for a single
    (already-scaled) row, as a list of {feature, shap_value, direction} dicts.
    """
    explainer = _get_explainer(name, features)
    shap_values = explainer(row)

    # For binary classifiers, SHAP may return values for both classes; take the
    # "positive class" (index 1) slice if present.
    values = shap_values.values
    if values.ndim == 3:
        values = values[:, :, 1]

    contributions = list(zip(features, values[0]))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)

    return [
        {
            "feature": feat,
            "shap_value": round(float(val), 4),
            "direction": "increases risk" if val > 0 else "decreases risk",
        }
        for feat, val in contributions[:top_k]
    ]


def generate_summary_plots(name: str, features: list[str]):
    model = joblib.load(MODELS_DIR / f"{name}_model.joblib")
    train_df = pd.read_csv(DATA_PROCESSED_DIR / f"{name}_train.csv")
    X = train_df[features].sample(min(150, len(train_df)), random_state=42)

    model_type = type(model).__name__
    if model_type in ("RandomForestClassifier", "XGBClassifier"):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X)
        values = shap_values.values
        if values.ndim == 3:
            values = values[:, :, 1]
    else:
        explainer = shap.Explainer(model.predict_proba, X)
        shap_values = explainer(X)
        values = shap_values.values[:, :, 1]

    fig = plt.figure(figsize=(8, 6))
    shap.summary_plot(values, X, feature_names=features, show=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("[%s] Saved SHAP summary plot", name)


def main():
    generate_summary_plots("heart", HEART_FEATURES)
    generate_summary_plots("diabetes", DIABETES_FEATURES)


if __name__ == "__main__":
    main()
