"""Streamlit UI for the Medical Diagnosis Assistant.

Talks to the FastAPI backend over HTTP (set API_BASE_URL env var if it's not running on
localhost:8000). Has three tabs: Heart Disease form, Diabetes form, and a free-text mode
that uses the LLM extraction endpoint.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# So `import src...` works whether Streamlit is launched from the repo root (normal case)
# or Streamlit Community Cloud invokes this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

API_BASE_URL = os.environ.get("API_BASE_URL", st.secrets.get("API_BASE_URL", "http://localhost:8000") if hasattr(st, "secrets") else "http://localhost:8000")

# On startup, set GROQ_API_KEY from Streamlit secrets if present (Streamlit Cloud has no
# separate backend process to set env vars for, so the LLM layer reads it from here).
if hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
    os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])


def call_backend(endpoint: str, payload: dict) -> dict:
    """Try the FastAPI backend first (fast fail if not running); fall back to calling
    the prediction/explanation logic in-process. This lets the exact same Streamlit app
    work both against a real deployed API (docker-compose, local dev) and standalone on
    Streamlit Community Cloud, where only this process runs.
    """
    try:
        resp = requests.post(f"{API_BASE_URL}{endpoint}", json=payload, timeout=3)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException:
        from src.services import (
            predict_diabetes_service,
            predict_heart_service,
            predict_nl_service,
        )

        if endpoint == "/predict/heart":
            return predict_heart_service(payload)
        elif endpoint == "/predict/diabetes":
            return predict_diabetes_service(payload)
        elif endpoint == "/predict/nl":
            return predict_nl_service(payload["dataset"], payload["text"])
        raise

st.set_page_config(page_title="Medical Diagnosis Assistant", page_icon="🩺", layout="centered")

st.title("🩺 Medical Diagnosis Assistant")
st.caption(
    "Educational ML + LLM demo — predicts heart disease / diabetes risk and explains "
    "the result in plain language. **Not a medical device or diagnosis.**"
)

tab_heart, tab_diabetes, tab_nl = st.tabs(
    ["❤️ Heart Disease", "🩸 Diabetes", "💬 Describe symptoms (LLM)"]
)


def render_result(result: dict):
    proba = result["risk_probability"]
    label = result["risk_label"]

    color = "red" if result["prediction"] == 1 else "green"
    st.markdown(f"### Result: :{color}[{label.title()}]  ({proba:.0%} probability)")
    st.progress(min(proba, 1.0))

    if result.get("explanation"):
        st.info(result["explanation"])

    with st.expander("Top contributing factors (SHAP)"):
        df = pd.DataFrame(result["top_factors"])
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.caption(f"Model used: `{result['model_used']}`")

    if result.get("fields_filled_with_defaults"):
        st.caption(
            "⚠️ These fields weren't found in your text, so dataset medians were used: "
            + ", ".join(result["fields_filled_with_defaults"])
        )


with tab_heart:
    st.subheader("Heart disease risk")
    with st.form("heart_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", 1, 120, 55)
            sex = st.selectbox("Sex", [("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
            cp = st.selectbox(
                "Chest pain type", [(0, "Typical angina"), (1, "Atypical angina"),
                                     (2, "Non-anginal"), (3, "Asymptomatic")],
                format_func=lambda x: x[1],
            )[0]
            trestbps = st.number_input("Resting blood pressure (mm Hg)", 60, 250, 130)
            chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 230)
            fbs = st.selectbox("Fasting blood sugar > 120 mg/dl?", [("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
            restecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
        with c2:
            thalach = st.number_input("Max heart rate achieved", 60, 250, 150)
            exang = st.selectbox("Exercise-induced angina?", [("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
            oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 10.0, 1.0, step=0.1)
            slope = st.selectbox("Slope of peak exercise ST segment (0-2)", [0, 1, 2])
            ca = st.selectbox("Number of major vessels colored (0-3)", [0, 1, 2, 3])
            thal = st.selectbox(
                "Thalassemia", [(1, "Normal"), (2, "Fixed defect"), (3, "Reversible defect")],
                format_func=lambda x: x[1],
            )[0]
        submitted = st.form_submit_button("Predict")

    if submitted:
        payload = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        }
        with st.spinner("Running model..."):
            try:
                result = call_backend("/predict/heart", payload)
                render_result(result)
            except Exception as e:
                st.error(f"Request failed: {e}")

with tab_diabetes:
    st.subheader("Diabetes risk")
    with st.form("diabetes_form"):
        c1, c2 = st.columns(2)
        with c1:
            pregnancies = st.number_input("Pregnancies", 0, 20, 2)
            glucose = st.number_input("Glucose", 0, 300, 120)
            bp = st.number_input("Blood pressure (diastolic)", 0, 200, 70)
            skin = st.number_input("Skin thickness (mm)", 0, 100, 20)
        with c2:
            insulin = st.number_input("Insulin", 0, 900, 80)
            bmi = st.number_input("BMI", 0.0, 80.0, 28.0, step=0.1)
            dpf = st.number_input("Diabetes pedigree function", 0.0, 3.0, 0.4, step=0.01)
            age_d = st.number_input("Age ", 1, 120, 35)
        submitted_d = st.form_submit_button("Predict")

    if submitted_d:
        payload = {
            "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": bp,
            "SkinThickness": skin, "Insulin": insulin, "BMI": bmi,
            "DiabetesPedigreeFunction": dpf, "Age": age_d,
        }
        with st.spinner("Running model..."):
            try:
                result = call_backend("/predict/diabetes", payload)
                render_result(result)
            except Exception as e:
                st.error(f"Request failed: {e}")

with tab_nl:
    st.subheader("Describe your symptoms")
    st.caption(
        "Requires `ANTHROPIC_API_KEY` set on the backend. Type a free-text description "
        "and Claude will extract the clinical fields, run the model, and explain the result."
    )
    dataset_choice = st.radio("Which risk to assess?", [("heart", "Heart disease"), ("diabetes", "Diabetes")],
                               format_func=lambda x: x[1])[0]
    example = (
        "I'm a 58 year old man with resting blood pressure around 145 and cholesterol "
        "of 250. I get chest pain during exercise and my max heart rate on a stress "
        "test was about 130."
        if dataset_choice == "heart"
        else "I'm a 45 year old woman, I've been pregnant 4 times, my glucose was 150, "
        "BMI is about 33, blood pressure 80."
    )
    text = st.text_area("Describe symptoms / history", value="", placeholder=example, height=120)

    if st.button("Analyze"):
        if not text.strip():
            st.warning("Please describe your symptoms first.")
        else:
            with st.spinner("Extracting features and running model..."):
                try:
                    result = call_backend(
                        "/predict/nl", {"dataset": dataset_choice, "text": text}
                    )
                    with st.expander("Extracted structured values"):
                        st.json(result.get("extracted_values", {}))
                    render_result(result)
                except Exception as e:
                    st.error(f"Request failed: {e}")

st.divider()
st.caption(
    "⚠️ This tool is for educational/portfolio purposes only and is **not** a substitute "
    "for professional medical advice, diagnosis, or treatment."
)
