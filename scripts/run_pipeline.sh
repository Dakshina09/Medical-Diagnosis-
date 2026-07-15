#!/usr/bin/env bash
# Runs the full pipeline end-to-end: download -> preprocess -> train -> evaluate -> explain
set -e

echo "Downloading datasets..."
python -m src.data.download

echo "Preprocessing..."
python -m src.data.preprocess

echo "Training models..."
python -m src.models.train

echo "Evaluating..."
python -m src.models.evaluate

echo "Generating SHAP explainability plots..."
python -m src.explainability.shap_explainer

echo "Done. Metrics in reports/, plots in reports/figures/, models in models/."
