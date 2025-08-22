import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

from data_utils import to_feature_df

DATA_DIR = Path("data")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def load_or_make_dataset(csv_path=None, n=4000, seed=42):
    """Load CSV or synthesize dataset"""
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if not {"domain", "label"}.issubset(df.columns):
            raise ValueError("CSV must contain columns: domain,label")
        return df

    rng = np.random.default_rng(seed)
    legit_words = ["news", "cloud", "shop", "bank", "media", "health", "travel", "sports", "tech", "finance"]
    tlds = [".com", ".org", ".net", ".io", ".co", ".ai"]

    legit = []
    for _ in range(n // 2):
        w1 = rng.choice(legit_words)
        w2 = rng.choice(legit_words)
        sep = "" if rng.random() < 0.75 else "-"
        dom = f"{w1}{sep}{w2}{rng.choice(tlds)}"
        legit.append(dom)

    alphabet = list("abcdefghijklmnopqrstuvwxyz0123456789")
    dga = []
    for _ in range(n // 2):
        length = rng.integers(10, 22)
        core = "".join(rng.choice(alphabet) for _ in range(length))
        dom = f"{core}{rng.choice(tlds)}"
        dga.append(dom)

    df = pd.DataFrame({"domain": legit + dga, "label": [0] * (n // 2) + [1] * (n // 2)})
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

def main():
    # Load or synthesize dataset
    DATA_DIR.mkdir(exist_ok=True)
    csv_in = os.environ.get("DGA_DATASET_CSV", "")
    df = load_or_make_dataset(csv_in if csv_in else None)
    df.to_csv(DATA_DIR / "dga_training.csv", index=False)

    # Feature extraction
    X = to_feature_df(df["domain"].tolist())
    y = df["label"].astype(int).values
    feature_order = list(X.columns)

    # Save background for SHAP
    bg = X.sample(n=min(200, len(X)), random_state=42)
    bg.to_csv(MODEL_DIR / "background.csv", index=False)
    with open(MODEL_DIR / "feature_order.json", "w") as f:
        json.dump(feature_order, f)

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train Random Forest
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    model_path = MODEL_DIR / "dga_model.pkl"
    joblib.dump(model, model_path)
    print(f"\nModel saved to: {model_path}")

    # Save feature order and background
    print("Saved model/feature_order.json and model/background.csv for analysis.")

if __name__ == "__main__":
    main()