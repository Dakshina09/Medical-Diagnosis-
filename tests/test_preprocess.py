import pandas as pd

from src.config import DATA_PROCESSED_DIR, DIABETES_FEATURES, HEART_FEATURES


def test_processed_heart_files_exist_and_are_scaled():
    train = pd.read_csv(DATA_PROCESSED_DIR / "heart_train.csv")
    test = pd.read_csv(DATA_PROCESSED_DIR / "heart_test.csv")

    assert set(HEART_FEATURES).issubset(train.columns)
    assert "target" in train.columns
    assert len(train) > len(test)

    # StandardScaler output should be roughly zero-mean per feature on the train set.
    for feat in HEART_FEATURES:
        assert abs(train[feat].mean()) < 0.5


def test_processed_diabetes_no_missing_values():
    train = pd.read_csv(DATA_PROCESSED_DIR / "diabetes_train.csv")
    assert set(DIABETES_FEATURES).issubset(train.columns)
    assert train[DIABETES_FEATURES].isna().sum().sum() == 0


def test_train_test_split_is_stratified_roughly():
    train = pd.read_csv(DATA_PROCESSED_DIR / "heart_train.csv")
    test = pd.read_csv(DATA_PROCESSED_DIR / "heart_test.csv")
    train_rate = train["target"].mean()
    test_rate = test["target"].mean()
    assert abs(train_rate - test_rate) < 0.1
