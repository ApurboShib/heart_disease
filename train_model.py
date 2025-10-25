"""
Quick training script to create app/model/heart_model.joblib without Jupyter.

Usage (from project root):
    python3 train_model.py

Behavior:
- If heart.csv exists in project root or notebooks/, trains on it.
- Otherwise, generates a small synthetic dataset with the expected feature names
    so you can proceed with deployment (not accuracy-focused).
"""

import os
import sys
import joblib
import numpy as np
from app.simple_model import SimpleRiskModel


FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


def find_dataset() -> str | None:
    candidates = [
        os.path.join(os.getcwd(), "heart.csv"),
        os.path.join(os.getcwd(), "notebooks", "heart.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def train_with_sklearn_if_available(X, y):
    """Try training a RandomForestClassifier if sklearn is installed; otherwise None."""
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score
    except Exception as e:
        print(f"scikit-learn not available: {e}. Falling back to SimpleRiskModel.")
        return None, None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return model, acc



def main():
    data_path = find_dataset()
    if data_path:
        try:
            import pandas as pd
            print(f"Loading dataset from: {data_path}")
            df = pd.read_csv(data_path)

            print("Dataset shape:", df.shape)
            print("Columns:", df.columns.tolist())

            if "target" not in df.columns:
                print("ERROR: 'target' column not found in dataset.")
                sys.exit(1)

            X = df.drop("target", axis=1).to_numpy()
            y = df["target"].to_numpy()
            used_feature_names = list(df.drop("target", axis=1).columns)
        except Exception as e:
            print(f"Pandas not available or failed to read CSV ({e}). Using synthetic data.")
            data_path = None  # fall back below
    else:
        print("heart.csv not found; generating a small synthetic dataset to proceed.")
        n = 600
        rng = np.random.default_rng(42)
        # Generate synthetic features within reasonable ranges
        X = {
            "age": rng.integers(29, 77, size=n),
            "sex": rng.integers(0, 2, size=n),
            "cp": rng.integers(0, 4, size=n),
            "trestbps": rng.integers(90, 200, size=n),
            "chol": rng.integers(120, 600, size=n),
            "fbs": rng.integers(0, 2, size=n),
            "restecg": rng.integers(0, 3, size=n),
            "thalach": rng.integers(70, 210, size=n),
            "exang": rng.integers(0, 2, size=n),
            "oldpeak": rng.normal(1.0, 0.8, size=n).clip(0, 6),
            "slope": rng.integers(0, 3, size=n),
            "ca": rng.integers(0, 5, size=n),
            "thal": rng.integers(0, 4, size=n),
        }
        X = np.column_stack([X[name] for name in FEATURE_NAMES])
        # Simple synthetic rule + noise for target
        age = X[:, 0]
        sex = X[:, 1]
        cp = X[:, 2]
        trestbps = X[:, 3]
        chol = X[:, 4]
        exang = X[:, 8]
        risk = (age > 50).astype(int) + (chol > 240).astype(int) + (trestbps > 140).astype(int) + exang.astype(int)
        y = ((risk + rng.integers(0, 2, size=n)) > 2).astype(int)
        used_feature_names = FEATURE_NAMES

    # Try scikit-learn first
    model, acc = train_with_sklearn_if_available(X, y)
    if model is None:
        model = SimpleRiskModel()
        # Compute a rough "accuracy" for logging only
        y_pred = model.predict(X)
        acc = (y_pred == y).mean() if y is not None else 0.5
        # Ensure the pickled class points to the importable module path
        try:
            model.__class__.__module__ = "app.simple_model"
        except Exception:
            pass
    print(f"Model accuracy: {acc:.4f}")

    out_dir = os.path.join("app", "model")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "heart_model.joblib")
    # If we used the fallback SimpleRiskModel, save portable parameters
    if isinstance(model, SimpleRiskModel):
        payload = {"__model__": "simple_linear", "weights": model.weights.tolist(), "bias": model.bias}
        joblib.dump(payload, out_path)
    else:
        joblib.dump(model, out_path)
    print(f"Model saved to: {out_path}")
    print("Feature names:", used_feature_names)


if __name__ == "__main__":
    main()
