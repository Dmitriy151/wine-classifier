"""Offline training: fit preprocessing only on the training partition."""

import hashlib
import json
from pathlib import Path

import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import SEED, TEST_SIZE, dataset_hash, schema, split_data


def train(artifact_dir: Path) -> dict:
    x_train, x_test, y_train, y_test = split_data()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.joblib"
    joblib.dump(model, model_path)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    report = {
        "model_id": digest[:12],
        "model_sha256": digest,
        "sklearn_version": sklearn.__version__,
        "dataset_sha256": dataset_hash(),
        "algorithm": "StandardScaler + LogisticRegression(max_iter=1000)",
        "random_state": SEED,
        "test_size": TEST_SIZE,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "accuracy": accuracy_score(y_test, prediction),
        "macro_f1": f1_score(y_test, prediction, average="macro"),
        "baseline_accuracy": accuracy_score(y_test, baseline.predict(x_test)),
        "confusion_matrix": confusion_matrix(y_test, prediction).tolist(),
        "features": [f["name"] for f in schema()["features"]],
        "evaluation": "Fixed stratified holdout; no hyperparameter search on test.",
    }
    (artifact_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
