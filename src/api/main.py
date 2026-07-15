"""FastAPI backend for the Medical Diagnosis Assistant.

Endpoints:
  GET  /health                 - liveness check
  POST /predict/heart          - structured heart disease risk prediction
  POST /predict/diabetes       - structured diabetes risk prediction
  POST /predict/nl             - free-text -> LLM extraction -> prediction -> LLM explanation
"""
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.services import predict_diabetes_service, predict_heart_service, predict_nl_service

app = FastAPI(
    title="Medical Diagnosis Assistant API",
    description="Heart disease + diabetes risk prediction with SHAP + LLM explanations. "
    "Educational project only — not a medical device.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HeartInput(BaseModel):
    age: float = Field(..., ge=0, le=120)
    sex: Literal[0, 1]
    cp: Literal[0, 1, 2, 3]
    trestbps: float = Field(..., ge=0, le=300)
    chol: float = Field(..., ge=0, le=700)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: float = Field(..., ge=0, le=250)
    exang: Literal[0, 1]
    oldpeak: float = Field(..., ge=0, le=10)
    slope: Literal[0, 1, 2]
    ca: Literal[0, 1, 2, 3, 4]
    thal: Literal[0, 1, 2, 3]


class DiabetesInput(BaseModel):
    Pregnancies: float = Field(..., ge=0, le=20)
    Glucose: float = Field(..., ge=0, le=300)
    BloodPressure: float = Field(..., ge=0, le=200)
    SkinThickness: float = Field(..., ge=0, le=100)
    Insulin: float = Field(..., ge=0, le=900)
    BMI: float = Field(..., ge=0, le=80)
    DiabetesPedigreeFunction: float = Field(..., ge=0, le=3)
    Age: float = Field(..., ge=0, le=120)


class NLInput(BaseModel):
    dataset: Literal["heart", "diabetes"]
    text: str = Field(..., min_length=5, description="Free-text patient description")


class PredictionResponse(BaseModel):
    prediction: int
    risk_probability: float
    risk_label: str
    top_factors: list
    model_used: str
    explanation: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/heart", response_model=PredictionResponse)
def predict_heart_endpoint(payload: HeartInput):
    try:
        return predict_heart_service(payload.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/diabetes", response_model=PredictionResponse)
def predict_diabetes_endpoint(payload: DiabetesInput):
    try:
        return predict_diabetes_service(payload.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/nl")
def predict_nl_endpoint(payload: NLInput):
    """Free-text patient description -> LLM extraction -> ML prediction -> LLM explanation.

    If some fields can't be extracted from the text, they're filled with dataset medians
    and reported back in `fields_filled_with_defaults` so the UI can be transparent about
    what was assumed.
    """
    try:
        return predict_nl_service(payload.dataset, payload.text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
