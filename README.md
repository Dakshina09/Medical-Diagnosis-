# 🩺 Medical Diagnosis Assistant

An end-to-end ML + LLM system that predicts **heart disease** and **diabetes** risk from
patient data, explains predictions with SHAP, and lets a user describe their symptoms in
**plain English** — an LLM extracts structured clinical features, runs them through the
trained models, and generates a plain-language, doctor-style explanation.

Built as a portfolio project demonstrating skills relevant to an **AI Engineer** role:
classic ML pipelines, model evaluation/explainability, LLM tool-use / structured
extraction, prompt engineering, REST API design, containerization, and testing.

> ⚠️ **Disclaimer:** This is an educational project, not a medical device. Predictions are
> not a substitute for professional medical advice.

---

## Architecture

```
                        ┌──────────────────────┐
                        │   Streamlit Frontend  │
                        │  (forms + free text)  │
                        └───────────┬───────────┘
                                    │ HTTP
                                    ▼
                        ┌──────────────────────┐
                        │     FastAPI Backend   │
                        │  /predict/heart       │
                        │  /predict/diabetes    │
                        │  /predict/nl  ─────┐  │
                        └───────────┬────────┼──┘
                                    │         │
                    ┌───────────────┘         └───────────────┐
                    ▼                                          ▼
        ┌───────────────────────┐                  ┌───────────────────────┐
        │  Sklearn/XGBoost model │                  │   Claude (LLM) layer   │
        │  + preprocessing       │                  │  - NL → structured JSON│
        │  + SHAP explainer      │                  │  - result → plain text │
        └───────────────────────┘                  └───────────────────────┘
```

## Features

- **Two full ML pipelines** (heart disease + diabetes): cleaning, feature engineering,
  train/test split, multi-model training (Logistic Regression, Random Forest, XGBoost)
  with cross-validation and hyperparameter search, automatic best-model selection by
  ROC-AUC.
- **Explainability**: SHAP values for global feature importance and per-prediction local
  explanations (which features pushed the risk up/down).
- **LLM structured extraction**: a patient can type "I'm a 45 year old man, my resting
  blood pressure is around 140, cholesterol 250, I get chest pain when exercising..." and
  Claude extracts it into the exact structured schema the model needs (with validation and
  graceful handling of missing fields).
- **LLM-generated explanations**: takes the model's prediction + top SHAP drivers and
  produces a plain-language, non-alarmist summary — no more "raw JSON scores" for the user.
- **Explanation validation harness** (`src/llm/validate_explanations.py`): since an LLM
  paraphrasing SHAP output is a real hallucination/misrepresentation risk — especially
  with a "medical" framing — every explanation is spot-checked against the model's actual
  top SHAP factors: does it name the correct feature, and does it get the direction
  (risk-increasing vs. -decreasing) right? This is a deterministic string-matching check
  against the raw SHAP output, not an LLM grading another LLM, and produces a concrete
  pass-rate report — see `reports/{dataset}_explanation_validation.json` after running it.
- **REST API** (FastAPI) with request validation (Pydantic), OpenAPI docs, health checks.
- **Interactive UI** (Streamlit) with manual entry forms and a chat-style free-text mode.
- **Testing**: unit tests for preprocessing + API integration tests.
- **Containerized**: Dockerfiles for API and UI + `docker-compose` to run both together.
- **CI**: GitHub Actions workflow running lint + tests on every push.

## Tech stack

`Python` · `scikit-learn` · `XGBoost` · `SHAP` · `FastAPI` · `Pydantic` · `Streamlit` ·
`Groq API (Llama 3.3)` · `Docker` · `pytest` · `GitHub Actions`

---

## Project structure

```
medical-diagnosis-assistant/
├── data/                  # raw + processed datasets (gitignored, downloaded via script)
├── src/
│   ├── data/              # download.py, preprocess.py
│   ├── models/            # train.py, evaluate.py, predict.py
│   ├── explainability/    # shap_explainer.py
│   ├── llm/               # extractor.py (NL→JSON), explainer.py (JSON→text)
│   └── api/                # FastAPI app
├── streamlit_app/          # UI
├── models/                 # saved model artifacts (.joblib)
├── reports/figures/        # confusion matrices, ROC curves, SHAP plots
├── tests/                  # pytest suite
├── scripts/                 # convenience shell scripts
└── .github/workflows/      # CI
```

---

## Setup (VS Code / local)

```bash
# 1. Clone / open this folder in VS Code
cd medical-diagnosis-assistant

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional, for the LLM features) set your free Groq API key
export GROQ_API_KEY=gsk_...                 # Windows: set GROQ_API_KEY=...

# 5. Download the datasets
python -m src.data.download

# 6. Run the full pipeline: preprocess → train → evaluate → explain
python -m src.data.preprocess
python -m src.models.train
python -m src.models.evaluate
python -m src.explainability.shap_explainer

# 7. Run tests
pytest -v

# 8. (Optional, needs GROQ_API_KEY) Spot-check the LLM explanation layer against raw SHAP
python -m src.llm.validate_explanations --dataset both --n 15

# 9. Start the API
uvicorn src.api.main:app --reload --port 8000
# Docs at http://localhost:8000/docs

# 10. In a second terminal, start the UI
streamlit run streamlit_app/app.py
```

### Or with Docker

```bash
docker compose up --build
# API      -> http://localhost:8000/docs
# Frontend -> http://localhost:8501
```

---

## Datasets

- **Heart Disease** (UCI / Cleveland, mirrored as CSV): 13 clinical features (age, sex,
  chest pain type, resting BP, cholesterol, fasting blood sugar, resting ECG, max heart
  rate, exercise-induced angina, ST depression, slope, number of major vessels, thalassemia)
  → binary target (presence of heart disease).
- **PIMA Indians Diabetes**: 8 features (pregnancies, glucose, blood pressure, skin
  thickness, insulin, BMI, diabetes pedigree function, age) → binary target (diabetic /
  not).

`src/data/download.py` fetches both from public mirrors automatically. If a mirror is
down, you can manually place `heart.csv` / `diabetes.csv` in `data/raw/` — see comments in
that file for expected column names.

## Deploying to GitHub + Streamlit Community Cloud

### 1. Push to GitHub

```bash
cd medical-diagnosis-assistant
git init
git add .
git commit -m "Initial commit: medical diagnosis assistant"
```

Create a new (empty, no README/license) repo on GitHub, then:

```bash
git remote add origin https://github.com/<your-username>/medical-diagnosis-assistant.git
git branch -M main
git push -u origin main
```

Note: `models/*.joblib` and `data/processed/*.csv` are **intentionally committed** (they're
small) so a fresh clone — or Streamlit Community Cloud — can serve predictions immediately
without needing to run the training pipeline first. If you retrain, just commit the updated
files.

### 2. Deploy the Streamlit app

This app has two services (FastAPI backend + Streamlit frontend), but Streamlit Community
Cloud only runs one process — the Streamlit app. To handle this, `streamlit_app/app.py` is
built to **call a real API if one's reachable, and fall back to calling the prediction
logic in-process if not**. So the same code works two ways:

- **Locally / Docker**: `docker compose up` runs both services; the UI talks to the API.
- **Streamlit Community Cloud**: only the Streamlit process runs; it falls back to calling
  `src/services.py` directly. No separate backend needed.

To deploy:

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **"Create app"** → choose your repo, branch `main`, and file path
   `streamlit_app/app.py`.
3. Under **"Advanced settings" → Secrets**, add (optional, enables the LLM tab):
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
4. Click **Deploy**. It'll install `requirements.txt` and launch — first boot takes a
   couple of minutes.

You'll get a live URL like `https://your-app-name.streamlit.app` — put that link on your
resume/portfolio next to this project.

**Optional (closer to the "real" architecture):** deploy the FastAPI backend separately
(e.g. [Render](https://render.com) or [Railway](https://railway.app) free tier, using the
included `Dockerfile`), then set `API_BASE_URL` as a Streamlit secret to point at it. The
UI will then use the real API instead of the fallback — useful if you want to demo the
actual FastAPI service in an interview.

## Model performance


After running the pipeline, metrics + plots land in `reports/`. Typical results on these
datasets: **~85-90% ROC-AUC** for heart disease, **~80-83% ROC-AUC** for diabetes with a
tuned Random Forest / XGBoost model (numbers vary slightly by random seed and data
version).

## Resume bullet points you can use

- *Built and deployed a full-stack ML system (FastAPI + Streamlit + Docker) predicting
  heart disease and diabetes risk from clinical data, achieving ~85-90% ROC-AUC via
  cross-validated model selection across Logistic Regression, Random Forest, and XGBoost.*
- *Designed an LLM-powered structured extraction layer (Groq/Llama 3.3, tool calling) that converts
  free-text patient descriptions into validated clinical feature vectors, enabling a
  natural-language front-end to a traditional ML pipeline.*
- *Integrated SHAP explainability to surface per-prediction feature attributions, and used
  an LLM to translate raw model output + SHAP values into plain-language explanations for
  non-technical users.*
- *Containerized the system with Docker Compose and set up CI (GitHub Actions) for
  automated linting and testing.*

## Next steps / extensions (good talking points in interviews)

- Add authentication + rate limiting to the API.
- Swap the extraction layer to use function calling / tool-use schemas for stricter
  validation.
- Add a vector store of medical guideline text and turn the explanation layer into a
  proper RAG pipeline.
- Deploy to a cloud host (Render, Fly.io, HF Spaces) with a live demo link.
- Add model monitoring / drift detection for a "production ML" story.
