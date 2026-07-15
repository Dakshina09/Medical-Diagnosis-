"""Natural-language -> structured clinical features, using Groq's free-tier LLM API
(OpenAI-compatible tool calling) to force a validated JSON schema out of free text.

This is the piece that turns "I'm a 50 year old man with chest pain when I exercise and
high cholesterol" into the exact dict the ML model expects — including flagging which
fields the user didn't mention, so the caller can ask a follow-up question or fall back to
population medians instead of guessing.

Get a free API key at https://console.groq.com/keys (no cost, rate-limited).
"""
import json
import os

from groq import Groq
from pydantic import BaseModel, Field, ValidationError

from src.config import (
    DIABETES_FEATURE_DESCRIPTIONS,
    DIABETES_FEATURES,
    HEART_FEATURE_DESCRIPTIONS,
    HEART_FEATURES,
)

# Groq's model lineup changes over time — check https://console.groq.com/docs/models for
# the current list of free-tier models if this one has been deprecated.
MODEL_NAME = "llama-3.3-70b-versatile"


class ExtractionResult(BaseModel):
    dataset: str = Field(description='"heart" or "diabetes"')
    values: dict
    missing_fields: list[str] = Field(default_factory=list)


def _build_tool_schema(dataset: str) -> dict:
    if dataset == "heart":
        features, descriptions = HEART_FEATURES, HEART_FEATURE_DESCRIPTIONS
    else:
        features, descriptions = DIABETES_FEATURES, DIABETES_FEATURE_DESCRIPTIONS

    properties = {
        feat: {"type": "number", "description": descriptions[feat]} for feat in features
    }
    return {
        "type": "function",
        "function": {
            "name": "record_patient_features",
            "description": (
                "Record the structured clinical feature values extracted from the "
                "patient's free-text description. Only include a field if it was stated "
                "or can be reasonably inferred; list anything you could not determine in "
                "missing_fields."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "values": {"type": "object", "properties": properties},
                    "missing_fields": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Feature names that could not be determined from the text.",
                    },
                },
                "required": ["values", "missing_fields"],
            },
        },
    }


def extract_features(dataset: str, patient_text: str) -> ExtractionResult:
    """dataset must be 'heart' or 'diabetes'. Returns an ExtractionResult; raises
    ValueError if the API key is missing or the LLM response can't be validated.
    """
    if dataset not in ("heart", "diabetes"):
        raise ValueError("dataset must be 'heart' or 'diabetes'")

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys "
            "and add it to a .env file (see .env.example) to enable natural-language "
            "extraction."
        )

    client = Groq(api_key=api_key)
    tool = _build_tool_schema(dataset)
    descriptions = HEART_FEATURE_DESCRIPTIONS if dataset == "heart" else DIABETES_FEATURE_DESCRIPTIONS

    system_prompt = (
        "You are a clinical data extraction assistant. Read the patient's free-text "
        "description and extract only the structured fields defined in the tool schema. "
        "Do not diagnose or add medical advice — this is pure data extraction. "
        f"Field meanings: {json.dumps(descriptions)}. "
        "If a value isn't stated and can't be reasonably inferred, leave it out of "
        "`values` and list it in `missing_fields` instead of guessing."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": patient_text},
        ],
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": "record_patient_features"}},
    )

    message = response.choices[0].message
    tool_calls = getattr(message, "tool_calls", None)
    if not tool_calls:
        raise ValueError("Model did not return a structured extraction.")

    try:
        args = json.loads(tool_calls[0].function.arguments)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model returned malformed JSON: {e}")

    try:
        return ExtractionResult(
            dataset=dataset,
            values=args.get("values", {}),
            missing_fields=args.get("missing_fields", []),
        )
    except ValidationError as e:
        raise ValueError(f"Could not validate LLM extraction: {e}")


if __name__ == "__main__":
    result = extract_features(
        "heart",
        "I'm a 58 year old man. My resting blood pressure is around 145 and cholesterol "
        "is 250. I sometimes get chest pain during exercise (angina) and my max heart "
        "rate on a stress test was about 130.",
    )
    print(result)
