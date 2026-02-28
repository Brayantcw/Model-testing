"""
Model v1: Logistic Regression wrapper.

Provides a consistent predict() interface for the serving layer.
"""

import os
import pickle
import numpy as np
from typing import List

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts", "v1")
CLASSES = ["setosa", "versicolor", "virginica"]


class ModelV1:
    version = "v1"
    algorithm = "Logistic Regression"

    def __init__(self):
        model_path = os.path.join(ARTIFACTS_DIR, "model.pkl")
        scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.pkl")

        with open(model_path, "rb") as f:
            self._model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            self._scaler = pickle.load(f)

    def predict(self, features: List[float]) -> dict:
        x = np.array(features).reshape(1, -1)
        x_scaled = self._scaler.transform(x)
        label_idx = int(self._model.predict(x_scaled)[0])
        probas = self._model.predict_proba(x_scaled)[0].tolist()

        return {
            "version": self.version,
            "algorithm": self.algorithm,
            "label": CLASSES[label_idx],
            "label_index": label_idx,
            "confidence": probas[label_idx],
            "probabilities": {cls: prob for cls, prob in zip(CLASSES, probas)},
        }
