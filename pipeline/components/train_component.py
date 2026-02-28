"""
KubeFlow Pipelines v2 — Training component.

Each component runs in its own container. The component:
  1. Loads the Iris dataset
  2. Trains the requested model version
  3. Outputs model artifact + metrics JSON
"""

from kfp import dsl
from kfp.dsl import Dataset, Model, Output, Metrics, Input


@dsl.component(
    base_image="python:3.10-slim",
    packages_to_install=["scikit-learn==1.4.2", "numpy==1.26.4"],
)
def train_model(
    model_version: str,          # "v1" or "v2"
    test_size: float,
    random_state: int,
    model_artifact: Output[Model],
    scaler_artifact: Output[Model],
    metrics_output: Output[Metrics],
):
    """
    Train a single model version and output artifacts + evaluation metrics.

    Parameters
    ----------
    model_version : "v1" | "v2"
    test_size     : fraction of data for evaluation (default 0.2)
    random_state  : reproducibility seed
    """
    import json
    import pickle
    import numpy as np
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report

    # ── Data ──────────────────────────────────────────────────────────────────
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target,
        test_size=test_size,
        random_state=random_state,
        stratify=iris.target,
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ── Model selection ───────────────────────────────────────────────────────
    if model_version == "v1":
        model = LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            multi_class="multinomial", random_state=random_state,
        )
        algorithm = "Logistic Regression"
    elif model_version == "v2":
        model = RandomForestClassifier(
            n_estimators=100, max_depth=5, min_samples_leaf=2,
            random_state=random_state, n_jobs=-1,
        )
        algorithm = "Random Forest"
    else:
        raise ValueError(f"Unknown version: {model_version}")

    # ── Train ─────────────────────────────────────────────────────────────────
    model.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    preds = model.predict(X_test)
    probas = model.predict_proba(X_test)
    acc = float(accuracy_score(y_test, preds))
    avg_conf = float(np.max(probas, axis=1).mean())

    print(f"[{model_version}] {algorithm}: accuracy={acc:.4f}, confidence={avg_conf:.4f}")
    print(classification_report(y_test, preds, target_names=iris.target_names))

    # ── Log KFP metrics ───────────────────────────────────────────────────────
    metrics_output.log_metric("accuracy", acc)
    metrics_output.log_metric("avg_confidence", avg_conf)
    metrics_output.log_metric("algorithm", algorithm)

    # ── Save artifacts ────────────────────────────────────────────────────────
    with open(model_artifact.path, "wb") as f:
        pickle.dump(model, f)

    with open(scaler_artifact.path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"Artifacts saved: {model_artifact.path}, {scaler_artifact.path}")
