"""
Train both model versions for A/B testing.

Model v1: Logistic Regression (stable baseline)
Model v2: Random Forest (challenger)

Dataset: Iris (150 samples, 4 features, 3 classes)
"""

import os
import json
import pickle
import argparse
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
CLASSES = ["setosa", "versicolor", "virginica"]


def prepare_data(test_size: float = 0.2, random_state: int = 42):
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler


def train_v1(X_train, y_train):
    """Logistic Regression — interpretable, fast, production-safe baseline."""
    model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        multi_class="multinomial",
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_v2(X_train, y_train):
    """Random Forest — higher capacity, ensemble challenger."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test, version: str):
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)
    acc = accuracy_score(y_test, preds)
    avg_confidence = float(np.max(proba, axis=1).mean())

    print(f"\n{'='*50}")
    print(f"  Model {version} Evaluation")
    print(f"{'='*50}")
    print(f"  Accuracy:   {acc:.4f}")
    print(f"  Avg conf.:  {avg_confidence:.4f}")
    print(f"\n{classification_report(y_test, preds, target_names=CLASSES)}")

    return {
        "version": version,
        "accuracy": acc,
        "avg_confidence": avg_confidence,
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "classification_report": classification_report(
            y_test, preds, target_names=CLASSES, output_dict=True
        ),
    }


def save_artifacts(version: str, model, scaler, metrics: dict):
    out_dir = os.path.join(ARTIFACTS_DIR, version)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "model.pkl"), "wb") as f:
        pickle.dump(model, f)

    with open(os.path.join(out_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"  Saved artifacts to {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Train A/B test models")
    parser.add_argument("--version", choices=["v1", "v2", "all"], default="all")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    print("Loading and splitting Iris dataset...")
    X_train, X_test, y_train, y_test, scaler = prepare_data(args.test_size)
    print(f"  Train: {len(X_train)} samples | Test: {len(X_test)} samples")

    results = {}

    if args.version in ("v1", "all"):
        print("\nTraining Model v1 (Logistic Regression)...")
        model_v1 = train_v1(X_train, y_train)
        metrics_v1 = evaluate(model_v1, X_test, y_test, "v1")
        save_artifacts("v1", model_v1, scaler, metrics_v1)
        results["v1"] = metrics_v1

    if args.version in ("v2", "all"):
        print("\nTraining Model v2 (Random Forest)...")
        model_v2 = train_v2(X_train, y_train)
        metrics_v2 = evaluate(model_v2, X_test, y_test, "v2")
        save_artifacts("v2", model_v2, scaler, metrics_v2)
        results["v2"] = metrics_v2

    if args.version == "all":
        print(f"\n{'='*50}")
        print("  A/B Comparison Summary")
        print(f"{'='*50}")
        for v, m in results.items():
            print(f"  {v}: accuracy={m['accuracy']:.4f}, confidence={m['avg_confidence']:.4f}")

        summary_path = os.path.join(ARTIFACTS_DIR, "comparison.json")
        os.makedirs(ARTIFACTS_DIR, exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Comparison saved to {summary_path}")


if __name__ == "__main__":
    main()
