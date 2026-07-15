"""Clean, impute, split, and scale both datasets.

Saves:
  - data/processed/{heart,diabetes}_train.csv / _test.csv
  - models/{heart,diabetes}_scaler.joblib
"""
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    DIABETES_FEATURES,
    DIABETES_RAW_PATH,
    DIABETES_TARGET,
    DIABETES_ZERO_AS_MISSING,
    DATA_PROCESSED_DIR,
    HEART_FEATURES,
    HEART_RAW_PATH,
    HEART_TARGET,
    MODELS_DIR,
    RANDOM_STATE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _split_and_scale(df: pd.DataFrame, features: list[str], target: str, name: str):
    X = df[features].copy()
    y = df[target].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=features, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=features, index=X_test.index
    )

    joblib.dump(scaler, MODELS_DIR / f"{name}_scaler.joblib")

    train_df = X_train_scaled.copy()
    train_df[target] = y_train.values
    test_df = X_test_scaled.copy()
    test_df[target] = y_test.values

    train_df.to_csv(DATA_PROCESSED_DIR / f"{name}_train.csv", index=False)
    test_df.to_csv(DATA_PROCESSED_DIR / f"{name}_test.csv", index=False)

    logger.info(
        "%s: train=%d rows, test=%d rows, positive rate train=%.2f test=%.2f",
        name, len(train_df), len(test_df), y_train.mean(), y_test.mean(),
    )


def preprocess_heart():
    df = pd.read_csv(HEART_RAW_PATH)
    # Drop exact duplicate rows, if any (this dataset commonly has ~1).
    before = len(df)
    df = df.drop_duplicates()
    logger.info("Heart: dropped %d duplicate rows", before - len(df))
    _split_and_scale(df, HEART_FEATURES, HEART_TARGET, "heart")


def preprocess_diabetes():
    df = pd.read_csv(DIABETES_RAW_PATH)
    before = len(df)
    df = df.drop_duplicates()
    logger.info("Diabetes: dropped %d duplicate rows", before - len(df))

    # In this dataset, 0 in these columns is physiologically implausible and really
    # represents a missing measurement, so we treat 0 as NaN and median-impute.
    df[DIABETES_ZERO_AS_MISSING] = df[DIABETES_ZERO_AS_MISSING].replace(0, np.nan)
    imputer = SimpleImputer(strategy="median")
    df[DIABETES_ZERO_AS_MISSING] = imputer.fit_transform(df[DIABETES_ZERO_AS_MISSING])
    joblib.dump(imputer, MODELS_DIR / "diabetes_imputer.joblib")

    _split_and_scale(df, DIABETES_FEATURES, DIABETES_TARGET, "diabetes")


def main():
    preprocess_heart()
    preprocess_diabetes()


if __name__ == "__main__":
    main()
