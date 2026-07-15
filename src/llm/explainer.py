"""Turn a structured model prediction (+ SHAP top factors) into a plain-language,
non-alarmist explanation a patient can actually read, using Groq's free-tier LLM API.
This is deliberately NOT a diagnosis generator — it explains what the model saw and
always includes a disclaimer.

See src/llm/validate_explanations.py for a spot-check harness that verifies these
explanations actually mention the SHAP-identified top factors (rather than trusting the
LLM's output blindly).
"""
import os

from groq import Groq

MODEL_NAME = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a health-literacy assistant that explains machine learning
risk-prediction output to patients in plain, calm, non-alarmist language.

Rules:
- You are explaining a statistical model's output, not making a diagnosis.
- Keep it to 3-5 short sentences.
- Mention the risk level in plain words (not just the raw probability).
- Explicitly name the 1-2 biggest contributing factors from the SHAP data, in plain
  English (e.g. "your cholesterol level" not "chol=1.2"), and say whether each one pushed
  the risk up or down — do not invent or omit the direction given in the data.
- Always end with a sentence recommending they discuss the result with a healthcare
  professional, and that this is not a medical diagnosis.
- Do not invent medical facts not supported by the given data."""


def generate_explanation(dataset: str, prediction_result: dict) -> str:
    """prediction_result is the dict returned by src.models.predict.predict_heart/diabetes."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return (
            "(LLM explanation unavailable: set GROQ_API_KEY to enable plain-language "
            f"explanations — free key at https://console.groq.com/keys.) Raw result: "
            f"{prediction_result['risk_label']} ({prediction_result['risk_probability']:.0%} "
            "probability)."
        )

    client = Groq(api_key=api_key)

    user_prompt = (
        f"Dataset: {dataset}\n"
        f"Risk label: {prediction_result['risk_label']}\n"
        f"Risk probability: {prediction_result['risk_probability']:.0%}\n"
        f"Top contributing factors (SHAP): {prediction_result['top_factors']}\n\n"
        "Write the plain-language explanation now."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        max_tokens=400,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content.strip()


if __name__ == "__main__":
    demo_result = {
        "prediction": 1,
        "risk_probability": 0.72,
        "risk_label": "high risk",
        "top_factors": [
            {"feature": "Glucose", "shap_value": 0.22, "direction": "increases risk"},
            {"feature": "BMI", "shap_value": 0.11, "direction": "increases risk"},
        ],
        "model_used": "LogisticRegression",
    }
    print(generate_explanation("diabetes", demo_result))
