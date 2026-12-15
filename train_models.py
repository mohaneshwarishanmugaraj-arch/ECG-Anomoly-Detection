"""
train_models.py
-----------------
Trains two models that mirror the paper's Edge/Cloud split:

  EDGE MODEL  : Logistic Regression on 10 hand-crafted features.
                Stands in for a quantized TinyML model (int8, <20KB) that
                would run directly on a microcontroller for near-zero-
                latency screening.

  CLOUD MODEL : Random Forest (200 trees) on the full raw 200-point window.
                Stands in for a larger model on cloud infrastructure that
                only needs to run on the subset of beats the edge model is
                unsure about, trading latency for accuracy.

Both models are saved to disk with joblib for use by hybrid_pipeline.py.
"""

import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from data_generator import generate_dataset
from features import extract_features_batch

MODEL_DIR = "models"


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Generating synthetic ECG dataset...")
    X, y, meta = generate_dataset(n_samples=4000, anomaly_ratio=0.25, seed=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=1
    )

    # ---------- EDGE MODEL (lightweight, feature-based) ----------
    print("\nTraining EDGE model (TinyML-style, feature-based Logistic Regression)...")
    F_train = extract_features_batch(X_train)
    F_test = extract_features_batch(X_test)

    scaler = StandardScaler().fit(F_train)
    F_train_s = scaler.transform(F_train)
    F_test_s = scaler.transform(F_test)

    edge_model = LogisticRegression(max_iter=1000)
    edge_model.fit(F_train_s, y_train)

    edge_pred = edge_model.predict(F_test_s)
    print(f"  Edge accuracy: {accuracy_score(y_test, edge_pred):.3f} | "
          f"F1: {f1_score(y_test, edge_pred):.3f}")

    # ---------- CLOUD MODEL (heavier, raw-signal-based) ----------
    print("\nTraining CLOUD model (Random Forest on raw waveform)...")
    cloud_model = RandomForestClassifier(
        n_estimators=200, max_depth=12, random_state=1, n_jobs=-1
    )
    cloud_model.fit(X_train, y_train)

    cloud_pred = cloud_model.predict(X_test)
    print(f"  Cloud accuracy: {accuracy_score(y_test, cloud_pred):.3f} | "
          f"F1: {f1_score(y_test, cloud_pred):.3f}")

    # ---------- Save artifacts ----------
    joblib.dump(edge_model, f"{MODEL_DIR}/edge_model.joblib")
    joblib.dump(scaler, f"{MODEL_DIR}/edge_scaler.joblib")
    joblib.dump(cloud_model, f"{MODEL_DIR}/cloud_model.joblib")
    print(f"\nSaved edge_model, edge_scaler, cloud_model to ./{MODEL_DIR}/")


if __name__ == "__main__":
    main()
