from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)

VALID_HEART_PAYLOAD = {
    "age": 58, "sex": 1, "cp": 0, "trestbps": 145, "chol": 250, "fbs": 0,
    "restecg": 1, "thalach": 130, "exang": 1, "oldpeak": 2.3, "slope": 1,
    "ca": 1, "thal": 3,
}

VALID_DIABETES_PAYLOAD = {
    "Pregnancies": 4, "Glucose": 150, "BloodPressure": 80, "SkinThickness": 30,
    "Insulin": 100, "BMI": 33.5, "DiabetesPedigreeFunction": 0.6, "Age": 45,
}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_heart_valid_payload():
    resp = client.post("/predict/heart", json=VALID_HEART_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in (0, 1)
    assert "explanation" in body


def test_predict_heart_invalid_payload_returns_422():
    bad_payload = dict(VALID_HEART_PAYLOAD)
    bad_payload["sex"] = 5  # not a valid literal (0 or 1)
    resp = client.post("/predict/heart", json=bad_payload)
    assert resp.status_code == 422


def test_predict_diabetes_valid_payload():
    resp = client.post("/predict/diabetes", json=VALID_DIABETES_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in (0, 1)


def test_predict_nl_without_api_key_returns_400():
    # In CI / this sandbox, GROQ_API_KEY is not set, so this should fail cleanly
    # with a 400 rather than crash.
    import os
    if os.environ.get("GROQ_API_KEY"):
        return  # skip assertion if a real key happens to be configured
    resp = client.post("/predict/nl", json={"dataset": "heart", "text": "58yo male, chest pain"})
    assert resp.status_code == 400
