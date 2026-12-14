"""Reproduce the published evaluation of a trusted local model, without fitting."""

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from wine_classifier.data import LABELS, dataset_hash, split_data
from wine_classifier.model import Predictor


def wilson(successes: int, total: int) -> list[float]:
    z = NormalDist().inv_cdf(0.975)
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half_width = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total**2))
        / denominator
    )
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def evaluate(artifact_dir: Path) -> dict:
    predictor = Predictor(artifact_dir)
    if predictor.report["dataset_sha256"] != dataset_hash():
        raise ValueError("Evaluation dataset does not match the training metadata")
    _, x_test, y_train, y_test = split_data()
    predicted = predictor.model.predict(x_test)
    report = classification_report(y_test, predicted, output_dict=True)
    correct = int(np.sum(predicted == y_test))
    per_class = []
    for k, label in enumerate(LABELS):
        mask = y_test == k
        per_class.append(
            {
                "class_id": k,
                "label": label,
                "train_support": int(np.sum(y_train == k)),
                "test_support": int(np.sum(mask)),
                "precision": report[str(k)]["precision"],
                "recall": report[str(k)]["recall"],
                "f1": report[str(k)]["f1-score"],
                "recall_wilson_95": wilson(
                    int(np.sum(predicted[mask] == k)), int(np.sum(mask))
                ),
            }
        )
    accuracy = accuracy_score(y_test, predicted)
    if not np.isclose(accuracy, predictor.report["accuracy"]):
        raise ValueError("Recomputed accuracy differs from saved training report")
    return {
        "model_id": predictor.report["model_id"],
        "model_sha256": predictor.report["model_sha256"],
        "dataset_sha256": dataset_hash(),
        "sklearn_version": predictor.report["sklearn_version"],
        "random_state": predictor.report["random_state"],
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "correct": correct,
        "accuracy": accuracy,
        "accuracy_wilson_95": wilson(correct, len(y_test)),
        "macro_f1": report["macro avg"]["f1-score"],
        "baseline_accuracy": predictor.report["baseline_accuracy"],
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
        "per_class": per_class,
        "interval_method": "Two-sided 95% Wilson score interval for proportions",
        "interval_scope": "Conditional fixed-model IID-binomial approximation; "
        "does not quantify training uncertainty or distribution shift. "
        "No interval is claimed for macro-F1.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("docs/evaluation.json"))
    args = parser.parse_args()
    result = evaluate(args.artifacts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
