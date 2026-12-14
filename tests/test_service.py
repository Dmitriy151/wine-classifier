import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score

from wine_classifier.api import create_app
from wine_classifier.data import schema, split_data
from wine_classifier.model import Predictor
from wine_classifier.training import train


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    train(path)
    return path


@pytest.fixture
def client(artifacts):
    with TestClient(create_app(artifacts)) as c:
        yield c


def test_scaler_uses_only_train_and_metrics_match_predictions(artifacts):
    x_train, x_test, _, y_test = split_data()
    predictor = Predictor(artifacts)
    np.testing.assert_allclose(
        predictor.model.named_steps["standardscaler"].mean_, x_train.mean(axis=0)
    )
    assert predictor.report["accuracy"] == accuracy_score(
        y_test, predictor.model.predict(x_test)
    )
    assert predictor.report["test_samples"] == len(y_test) == 45


def test_training_is_repeatable(artifacts, tmp_path):
    train(tmp_path)
    x_test = split_data()[1]
    np.testing.assert_allclose(
        Predictor(artifacts).model.predict_proba(x_test),
        Predictor(tmp_path).model.predict_proba(x_test),
    )


def test_browser_assets_health_and_metadata(client):
    assert client.get("/").status_code == 200
    assert "text/html" in client.get("/").headers["content-type"]
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/metadata").json()["features"]) == 13


def test_http_matches_loaded_model_and_probabilities_sum_to_one(client, artifacts):
    values = schema()["examples"][0]["values"]
    response = client.post("/predict", json={"values": values})
    assert response.status_code == 200
    data = response.json()
    assert data == Predictor(artifacts).predict(values)
    assert sum(p["value"] for p in data["probabilities"]) == pytest.approx(1)
    assert data["class_id"] in (0, 1, 2)


@pytest.mark.parametrize(
    "values",
    [[], [1] * 12, [1] * 14, [-1] * 13, [10001] * 13, ["text"] * 13, [None] * 13],
)
def test_invalid_input_rejected(client, values):
    assert client.post("/predict", json={"values": values}).status_code == 422


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_values_rejected(client, value):
    assert client.post("/predict", json={"values": [value] * 13}).status_code == 422


def test_unknown_fields_rejected(client):
    response = client.post("/predict", json={"values": [1] * 13, "target": 1})
    assert response.status_code == 422


def test_untrained_service_does_not_train_itself(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json={"values": [1] * 13}).status_code == 503
    assert not list(tmp_path.iterdir())


def test_corrupt_artifact_detected_before_loading(artifacts, tmp_path):
    (tmp_path / "model.joblib").write_bytes(b"corrupt")
    (tmp_path / "metrics.json").write_text(json.dumps(Predictor(artifacts).report))
    with pytest.raises(ValueError, match="checksum"):
        Predictor(tmp_path)
