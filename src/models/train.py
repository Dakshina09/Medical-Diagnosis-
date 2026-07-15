"""Train Logistic Regression, Random Forest, and XGBoost on each dataset, pick the best
model per dataset by cross-validated ROC-AUC, refit it on the full training set, and save
it to models/{name}_model.joblib along with a metrics JSON.
"""
import json
import logging

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from src.config import (
    DATA_PROCESSED_DIR,
    DIABETES_FEATURES,
    DIABETES_TARGET,
    HEART_FEATURES,
    HEART_TARGET,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CANDIDATES = {
    "logistic_regression": (
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        {"C": [0.01, 0.1, 1, 10]},
    ),
    "random_forest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [200, 400], "max_depth": [3, 5, None], "min_samples_leaf": [1, 2, 4]},
    ),
    "xgboost": (
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"),
        {"n_estimators": [100, 300], "max_depth": [2, 3, 4], "learning_rate": [0.05, 0.1]},
    ),
}


def train_and_select(name: str, features: list[str], target: str) -> dict:
    train_df = pd.read_csv(DATA_PROCESSED_DIR / f"{name}_train.csv")
    X_train, y_train = train_df[features], train_df[target]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    best_model, best_name, best_score = None, None, -1.0

    for cand_name, (estimator, param_grid) in CANDIDATES.items():
        search = GridSearchCV(estimator, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        results[cand_name] = {
            "best_params": search.best_params_,
            "cv_roc_auc": round(search.best_score_, 4),
        }
        logger.info(
            "[%s] %s: CV ROC-AUC=%.4f params=%s",
            name, cand_name, search.best_score_, search.best_params_,
        )
        if search.best_score_ > best_score:
            best_model, best_name, best_score = search.best_estimator_, cand_name, search.best_score_

    joblib.dump(best_model, MODELS_DIR / f"{name}_model.joblib")
    results["selected_model"] = best_name
    results["selected_cv_roc_auc"] = round(best_score, 4)

    metrics_path = REPORTS_DIR / f"{name}_training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("[%s] Selected model: %s (CV ROC-AUC=%.4f) -> saved to %s",
                name, best_name, best_score, MODELS_DIR / f"{name}_model.joblib")
    return results


def main():
    train_and_select("heart", HEART_FEATURES, HEART_TARGET)
    train_and_select("diabetes", DIABETES_FEATURES, DIABETES_TARGET)


if __name__ == "__main__":
    main()
