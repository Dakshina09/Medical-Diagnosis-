"""Evaluate the saved model for each dataset on the held-out test set: classification
report, confusion matrix plot, and ROC curve plot, all saved to reports/.
"""
import json
import logging

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    roc_auc_score,
)

from src.config import (
    DATA_PROCESSED_DIR,
    DIABETES_FEATURES,
    DIABETES_TARGET,
    FIGURES_DIR,
    HEART_FEATURES,
    HEART_TARGET,
    MODELS_DIR,
    REPORTS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate(name: str, features: list[str], target: str):
    model = joblib.load(MODELS_DIR / f"{name}_model.joblib")
    test_df = pd.read_csv(DATA_PROCESSED_DIR / f"{name}_test.csv")
    X_test, y_test = test_df[features], test_df[target]

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_proba)
    report["test_roc_auc"] = auc

    with open(REPORTS_DIR / f"{name}_test_metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    logger.info("[%s] Test ROC-AUC=%.4f, accuracy=%.4f", name, auc, report["accuracy"])

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues")
    ax.set_title(f"{name.title()} - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
    ax.set_title(f"{name.title()} - ROC Curve (AUC={auc:.3f})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_roc_curve.png", dpi=150)
    plt.close(fig)

    return report


def main():
    evaluate("heart", HEART_FEATURES, HEART_TARGET)
    evaluate("diabetes", DIABETES_FEATURES, DIABETES_TARGET)


if __name__ == "__main__":
    main()
