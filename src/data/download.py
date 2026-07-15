"""Download the raw datasets from public mirrors into data/raw/.

If a mirror ever goes down, download the datasets manually and place them at:
  - data/raw/heart.csv     (columns: age,sex,cp,trestbps,chol,fbs,restecg,thalach,
                             exang,oldpeak,slope,ca,thal,target)
  - data/raw/diabetes.csv  (columns: Pregnancies,Glucose,BloodPressure,SkinThickness,
                             Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome)

Sources:
  - UCI Heart Disease (Cleveland): https://archive.ics.uci.edu/dataset/45/heart+disease
  - PIMA Indians Diabetes: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
"""
import logging

import pandas as pd
import requests

from src.config import (
    DIABETES_COLUMNS,
    DIABETES_CSV_URL,
    DIABETES_RAW_PATH,
    HEART_CSV_URL,
    HEART_RAW_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _download(url: str, dest_path, **read_csv_kwargs) -> pd.DataFrame:
    logger.info("Downloading %s", url)
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(resp.content)
    df = pd.read_csv(dest_path, **read_csv_kwargs)
    logger.info("Saved %s (%d rows, %d cols)", dest_path, *df.shape)
    return df


def download_heart() -> pd.DataFrame:
    return _download(HEART_CSV_URL, HEART_RAW_PATH)


def download_diabetes() -> pd.DataFrame:
    # This mirror has no header row, so we assign the standard PIMA column names.
    df = _download(DIABETES_CSV_URL, DIABETES_RAW_PATH, header=None, names=DIABETES_COLUMNS)
    # Re-save with header so downstream code can just pd.read_csv() normally.
    df.to_csv(DIABETES_RAW_PATH, index=False)
    return df


def main():
    heart_df = download_heart()
    diabetes_df = download_diabetes()
    logger.info("Heart disease target distribution:\n%s", heart_df["target"].value_counts())
    logger.info("Diabetes target distribution:\n%s", diabetes_df["Outcome"].value_counts())


if __name__ == "__main__":
    main()
