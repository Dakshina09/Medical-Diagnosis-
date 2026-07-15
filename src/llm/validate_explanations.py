"""Validate the LLM explanation layer against ground truth: does the plain-language
explanation actually mention the feature(s) SHAP identified as the top drivers of the
prediction, and does it get the direction (risk-increasing vs. risk-decreasing) right?

This is deliberately a cheap, deterministic check rather than "use an LLM to grade the
LLM" — an explanation either mentions cholesterol or it doesn't, and that's checkable with
string matching against the alias lists in src/config.py. It won't catch every kind of
inaccuracy (e.g. a technically-mentioned factor described with the wrong direction of
effect, or a subtly misleading magnitude), so we also do a lightweight direction check.

Usage:
    python -m src.llm.validate_explanations --dataset heart --n 15
    python -m src.llm.validate_explanations --dataset diabetes --n 15

Requires GROQ_API_KEY to be set (real explanations are needed to validate against).
Writes a report to reports/{dataset}_explanation_validation.json and prints a summary.
"""
import argparse
import json
import logging
import os

import pandas as pd

from src.config import (
    DIABETES_FEATURE_ALIASES,
    DIABETES_RAW_PATH,
    HEART_FEATURE_ALIASES,
    HEART_RAW_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.llm.explainer import generate_explanation
from src.models.predict import predict_diabetes, predict_heart

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Words that suggest the explanation is describing a factor as risk-increasing.
INCREASE_WORDS = ["increas", "higher risk", "raises", "elevated risk", "contribut"]
DECREASE_WORDS = ["decreas", "lower risk", "reduces", "lowers", "protective"]


def _mentions_feature(text: str, dataset: str, feature: str) -> bool:
    aliases = HEART_FEATURE_ALIASES if dataset == "heart" else DIABETES_FEATURE_ALIASES
    text_lower = text.lower()
    return any(alias in text_lower for alias in aliases.get(feature, [feature.lower()]))


def _direction_consistent(text: str, actual_direction: str) -> bool | None:
    """Best-effort check: if the explanation uses risk-increasing language anywhere near
    an increasing factor mention (or vice versa), call it consistent. Returns None if we
    can't tell (no directional language found at all) rather than guessing.
    """
    text_lower = text.lower()
    has_increase_lang = any(w in text_lower for w in INCREASE_WORDS)
    has_decrease_lang = any(w in text_lower for w in DECREASE_WORDS)

    if not has_increase_lang and not has_decrease_lang:
        return None
    if actual_direction == "increases risk":
        return has_increase_lang
    return has_decrease_lang


def validate_dataset(dataset: str, n: int = 15) -> dict:
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is not set — validation needs real LLM output to check against. "
            "Set it in your .env file and re-run."
        )

    raw_path = HEART_RAW_PATH if dataset == "heart" else DIABETES_RAW_PATH
    predict_fn = predict_heart if dataset == "heart" else predict_diabetes

    df = pd.read_csv(raw_path)
    target_col = "target" if dataset == "heart" else "Outcome"
    sample = df.drop(columns=[target_col]).sample(n=min(n, len(df)), random_state=RANDOM_STATE)

    records = []
    for _, row in sample.iterrows():
        result = predict_fn(row.to_dict())
        explanation = generate_explanation(dataset, result)

        top_factor = result["top_factors"][0]
        second_factor = result["top_factors"][1] if len(result["top_factors"]) > 1 else None

        top1_mentioned = _mentions_feature(explanation, dataset, top_factor["feature"])
        top2_mentioned = (
            top1_mentioned
            or (second_factor and _mentions_feature(explanation, dataset, second_factor["feature"]))
        )
        direction_ok = _direction_consistent(explanation, top_factor["direction"])

        records.append({
            "risk_label": result["risk_label"],
            "risk_probability": result["risk_probability"],
            "top_factor": top_factor,
            "explanation": explanation,
            "top1_factor_mentioned": top1_mentioned,
            "top1_or_top2_mentioned": top2_mentioned,
            "direction_consistent": direction_ok,
        })

    n_checked = len(records)
    top1_rate = sum(r["top1_factor_mentioned"] for r in records) / n_checked
    top1_or_2_rate = sum(r["top1_or_top2_mentioned"] for r in records) / n_checked
    direction_checkable = [r for r in records if r["direction_consistent"] is not None]
    direction_rate = (
        sum(r["direction_consistent"] for r in direction_checkable) / len(direction_checkable)
        if direction_checkable else None
    )

    summary = {
        "dataset": dataset,
        "n_checked": n_checked,
        "top1_factor_mention_rate": round(top1_rate, 3),
        "top1_or_top2_factor_mention_rate": round(top1_or_2_rate, 3),
        "direction_consistency_rate": round(direction_rate, 3) if direction_rate is not None else None,
        "direction_checkable_n": len(direction_checkable),
        "records": records,
    }

    out_path = REPORTS_DIR / f"{dataset}_explanation_validation.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "[%s] n=%d | top-1 factor mentioned: %.0f%% | top-1-or-2 mentioned: %.0f%% | "
        "direction consistent: %s (n=%d checkable) -> %s",
        dataset, n_checked, top1_rate * 100, top1_or_2_rate * 100,
        f"{direction_rate * 100:.0f}%" if direction_rate is not None else "N/A",
        len(direction_checkable), out_path,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["heart", "diabetes", "both"], default="both")
    parser.add_argument("--n", type=int, default=15)
    args = parser.parse_args()

    datasets = ["heart", "diabetes"] if args.dataset == "both" else [args.dataset]
    for ds in datasets:
        validate_dataset(ds, n=args.n)


if __name__ == "__main__":
    main()
