"""Central configuration: paths, dataset schemas, feature definitions.

Keeping this in one place means the download/preprocess/train/api/llm modules all agree
on column names and feature order, which matters a lot once you serialize a model and a
scaler separately.
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Heart Disease (UCI / Cleveland) schema
# ---------------------------------------------------------------------------
HEART_CSV_URL = "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv"
HEART_RAW_PATH = DATA_RAW_DIR / "heart.csv"
HEART_TARGET = "target"

HEART_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

HEART_FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (0-3: typical angina, atypical angina, non-anginal, asymptomatic)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
    "restecg": "Resting ECG results (0-2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes, 0 = no)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of the peak exercise ST segment (0-2)",
    "ca": "Number of major vessels colored by fluoroscopy (0-3)",
    "thal": "Thalassemia (1 = normal, 2 = fixed defect, 3 = reversible defect)",
}

# ---------------------------------------------------------------------------
# PIMA Indians Diabetes schema
# ---------------------------------------------------------------------------
DIABETES_CSV_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
DIABETES_RAW_PATH = DATA_RAW_DIR / "diabetes.csv"
DIABETES_TARGET = "Outcome"

DIABETES_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
]

DIABETES_FEATURES = [c for c in DIABETES_COLUMNS if c != DIABETES_TARGET]

DIABETES_FEATURE_DESCRIPTIONS = {
    "Pregnancies": "Number of times pregnant",
    "Glucose": "Plasma glucose concentration (2-hour oral glucose tolerance test)",
    "BloodPressure": "Diastolic blood pressure (mm Hg)",
    "SkinThickness": "Triceps skin fold thickness (mm)",
    "Insulin": "2-hour serum insulin (mu U/ml)",
    "BMI": "Body mass index",
    "DiabetesPedigreeFunction": "Diabetes pedigree function (genetic risk score)",
    "Age": "Age in years",
}

# Columns in the PIMA dataset where 0 is not physiologically plausible and really means
# "missing" (nobody has 0 blood pressure or 0 BMI). We impute these during preprocessing.
DIABETES_ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Plain-language aliases per feature, used by src/llm/validate_explanations.py to check
# whether a generated explanation actually mentions the feature(s) SHAP identified as the
# top drivers of a given prediction (a cheap, deterministic hallucination/omission check —
# no LLM judging another LLM).
HEART_FEATURE_ALIASES = {
    "age": ["age"],
    "sex": ["sex", "male", "female", "gender"],
    "cp": ["chest pain"],
    "trestbps": ["blood pressure", "resting blood pressure", "bp"],
    "chol": ["cholesterol"],
    "fbs": ["fasting blood sugar", "blood sugar"],
    "restecg": ["ecg", "electrocardiogram"],
    "thalach": ["heart rate"],
    "exang": ["angina", "exercise-induced"],
    "oldpeak": ["st depression", "oldpeak"],
    "slope": ["st segment", "slope"],
    "ca": ["major vessels", "vessels", "fluoroscopy"],
    "thal": ["thalassemia", "thal"],
}

DIABETES_FEATURE_ALIASES = {
    "Pregnancies": ["pregnan"],
    "Glucose": ["glucose", "blood sugar"],
    "BloodPressure": ["blood pressure"],
    "SkinThickness": ["skin thickness", "skin fold"],
    "Insulin": ["insulin"],
    "BMI": ["bmi", "body mass"],
    "DiabetesPedigreeFunction": ["pedigree", "genetic", "family history"],
    "Age": ["age"],
}

