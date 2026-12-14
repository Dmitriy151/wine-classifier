"""Read trusted locally trained artifacts; inference never calls fit."""

import hashlib
import json
from pathlib import Path

import joblib
import sklearn

from .data import LABELS, schema


class Predictor:
    def __init__(self, artifact_dir: Path):
        model_path = artifact_dir / "model.joblib"
        self.report = json.loads(
            (artifact_dir / "metrics.json").read_text(encoding="utf-8")
        )
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != self.report["model_sha256"]:
            raise ValueError("Model and metrics checksum mismatch; retrain the model")
        if self.report["sklearn_version"] != sklearn.__version__:
            raise ValueError("scikit-learn version mismatch; retrain the model")
        names = [f["name"] for f in schema()["features"]]
        if self.report["features"] != names:
            raise ValueError("Feature schema mismatch; retrain the model")
        # joblib is only for our own training output, never for uploaded files.
        self.model = joblib.load(model_path)
        if self.model.n_features_in_ != 13 or self.model.classes_.tolist() != [0, 1, 2]:
            raise ValueError("Unexpected trained model schema")

    def predict(self, values: list[float]) -> dict:
        probabilities = self.model.predict_proba([values])[0]
        class_id = int(self.model.classes_[probabilities.argmax()])
        return {
            "class_id": class_id,
            "label": LABELS[class_id],
            "model_id": self.report["model_id"],
            "probabilities": [
                {"class_id": int(k), "label": LABELS[int(k)], "value": float(p)}
                for k, p in zip(self.model.classes_, probabilities, strict=True)
            ],
        }
