import os
import json
import numpy as np
import pandas as pd
import shap
import joblib
from typing import Dict, Any

import google.generativeai as genai

from data_utils import extract_features
from playbook_gen import infer_playbook

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "dga_model.pkl")
FEATURE_ORDER_PATH = os.path.join(MODEL_DIR, "feature_order.json")
BACKGROUND_PATH = os.path.join(MODEL_DIR, "background.csv")

def ensure_env():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Run 1_train_simple.py first.")
    if not os.path.exists(FEATURE_ORDER_PATH):
        raise FileNotFoundError("feature_order.json missing.")
    if not os.path.exists(BACKGROUND_PATH):
        raise FileNotFoundError("background.csv missing.")

def predict_proba(model, df_features):
    """Returns probability of class '1' (DGA)"""
    return model.predict_proba(df_features)[:, 1]

def explain_with_shap(model, x_row, background):
    """Kernel SHAP explanation"""
    def f_predict(m):
        df = pd.DataFrame(m, columns=x_row.columns)
        return predict_proba(model, df)

    explainer = shap.KernelExplainer(f_predict, background.values)
    shap_values = explainer.shap_values(x_row.values, nsamples=50)
    return dict(zip(x_row.columns.tolist(), shap_values[0].tolist()))

def to_summary(domain, proba, shap_scores, feats):
    top = sorted(shap_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    lines = [f"Domain: {domain}",
             f"Prediction: {'DGA' if proba >= 0.5 else 'Legitimate'} (p={proba:.3f})",
             "Top contributors (feature=SHAP, value):"]
    for k, v in top:
        lines.append(f"- {k} = {v:+.4f}, val={feats.get(k)}")
    return "\n".join(lines)

def gen_playbook_with_gemini(summary_text):
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        return "No GOOGLE_API_KEY set. Skipping GenAI playbook.\n" + summary_text
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-pro")
    prompt = (
        "You are an incident response assistant. Given the following classification and SHAP explanation, "
        "write a prescriptive, step-by-step incident response playbook tailored to the observed indicators. "
        "Include containment, hunting, validation, and follow-up actions. Be concise and actionable.\n\n"
        f"{summary_text}"
    )
    resp = model.generate_content(prompt)
    return resp.text or "No content generated."

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, help="Domain to analyze")
    args = parser.parse_args()

    ensure_env()

    # Load model and metadata
    model = joblib.load(MODEL_PATH)
    with open(FEATURE_ORDER_PATH, "r") as f:
        feature_order = json.load(f)
    background = pd.read_csv(BACKGROUND_PATH)

    # Build feature frame
    feats = extract_features(args.domain)
    x_row = pd.DataFrame([[feats[f] for f in feature_order]], columns=feature_order)

    # Predict
    proba = float(predict_proba(model, x_row)[0])

    # SHAP explanation
    shap_scores = explain_with_shap(model, x_row, background[feature_order])

    # Deterministic playbook
    top_contrib_sorted = sorted(
        [{"feature": k, "value": feats[k], "shap": v} for k, v in shap_scores.items()],
        key=lambda r: abs(r["shap"]), reverse=True
    )
    prescriptive = infer_playbook(top_contrib_sorted, int(proba >= 0.5))

    # Summary for GenAI
    summary = to_summary(args.domain, proba, shap_scores, feats)
    genai_playbook = gen_playbook_with_gemini(summary)

    print("\n=== Summary ===")
    print(summary)
    print("\n=== Deterministic Playbook ===")
    print(json.dumps(prescriptive, indent=2))
    print("\n=== GenAI Playbook ===")
    print(genai_playbook)

if __name__ == "__main__":
    main()