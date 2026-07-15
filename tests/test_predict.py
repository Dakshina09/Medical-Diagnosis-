from src.models.predict import predict_diabetes, predict_heart

SAMPLE_HEART = {
    "age": 58, "sex": 1, "cp": 0, "trestbps": 145, "chol": 250, "fbs": 0,
    "restecg": 1, "thalach": 130, "exang": 1, "oldpeak": 2.3, "slope": 1,
    "ca": 1, "thal": 3,
}

SAMPLE_DIABETES = {
    "Pregnancies": 4, "Glucose": 150, "BloodPressure": 80, "SkinThickness": 30,
    "Insulin": 100, "BMI": 33.5, "DiabetesPedigreeFunction": 0.6, "Age": 45,
}


def test_predict_heart_returns_expected_keys():
    result = predict_heart(SAMPLE_HEART)
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["risk_probability"] <= 1.0
    assert result["risk_label"] in ("high risk", "low risk")
    assert len(result["top_factors"]) > 0
    assert "feature" in result["top_factors"][0]
    assert "shap_value" in result["top_factors"][0]


def test_predict_diabetes_returns_expected_keys():
    result = predict_diabetes(SAMPLE_DIABETES)
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["risk_probability"] <= 1.0
    assert len(result["top_factors"]) > 0


def test_predict_diabetes_handles_zero_as_missing():
    # SkinThickness=0 should be imputed rather than crash or silently bias the model.
    sample = dict(SAMPLE_DIABETES)
    sample["SkinThickness"] = 0
    result = predict_diabetes(sample)
    assert result["prediction"] in (0, 1)


def test_higher_glucose_increases_diabetes_risk():
    low = predict_diabetes({**SAMPLE_DIABETES, "Glucose": 90})
    high = predict_diabetes({**SAMPLE_DIABETES, "Glucose": 200})
    assert high["risk_probability"] > low["risk_probability"]
