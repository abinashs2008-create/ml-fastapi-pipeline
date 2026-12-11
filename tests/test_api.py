"""Offline FastAPI TestClient integration tests for health and prediction routes."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ml_service.app import create_app
from ml_service.train import train_and_evaluate

VALID_HIGH_RISK_PAYLOAD: dict[str, Any] = {
    "tenure_months": 3,
    "monthly_charges": 120.0,
    "total_charges": 360.0,
    "support_tickets_90d": 5,
    "payment_failures_12m": 2,
    "usage_score": 20.0,
    "contract_type": "month-to-month",
    "plan_tier": "basic",
    "payment_method": "electronic_invoice",
    "region": "na",
}

VALID_LOW_RISK_PAYLOAD: dict[str, Any] = {
    "tenure_months": 54,
    "monthly_charges": 55.0,
    "total_charges": 2970.0,
    "support_tickets_90d": 0,
    "payment_failures_12m": 0,
    "usage_score": 88.0,
    "contract_type": "two-year",
    "plan_tier": "enterprise",
    "payment_method": "credit_card",
    "region": "eu",
}


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Train deterministic artifacts into tmp_path and yield an initialized TestClient."""
    train_and_evaluate(output_dir=tmp_path, n_samples=500, random_state=42)
    app = create_app(
        model_path=tmp_path / "model.joblib",
        metrics_path=tmp_path / "metrics.json",
    )
    with TestClient(app) as test_client:
        yield test_client


def test_health_returns_200(client: TestClient) -> None:
    """GET /health returns 200 with loaded status and model evaluation metrics."""
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"] == "1.0.0"
    assert set(body["metrics"].keys()) == {"roc_auc", "f1", "precision", "recall"}


def test_health_env_var_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan resolves MODEL_PATH and METRICS_PATH from environment variables."""
    train_and_evaluate(output_dir=tmp_path, n_samples=300, random_state=42)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.joblib"))
    monkeypatch.setenv("METRICS_PATH", str(tmp_path / "metrics.json"))

    with TestClient(create_app()) as env_client:
        response = env_client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_returns_200(client: TestClient) -> None:
    """POST /predict returns calibrated probability, boolean churn, and risk tier."""
    high_resp = client.post("/predict", json=VALID_HIGH_RISK_PAYLOAD)
    low_resp = client.post("/predict", json=VALID_LOW_RISK_PAYLOAD)

    assert high_resp.status_code == 200
    assert low_resp.status_code == 200

    high_body = high_resp.json()
    low_body = low_resp.json()

    for body in (high_body, low_body):
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert isinstance(body["predicted_churn"], bool)
        assert body["risk_tier"] in {"low", "medium", "high"}
        assert body["model_version"] == "1.0.0"

    assert high_body["churn_probability"] > low_body["churn_probability"]


def test_predict_handles_optional_nulls_and_unseen_category_200(
    client: TestClient,
) -> None:
    """Optional nulls are imputed and unseen categorical strings succeed with 200."""
    payload = {
        "tenure_months": 12,
        "monthly_charges": 79.0,
        "total_charges": None,
        "support_tickets_90d": 1,
        "payment_failures_12m": 0,
        "usage_score": None,
        "contract_type": "quarterly-pilot",
        "plan_tier": "standard",
        "payment_method": "credit_card",
        "region": None,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_tier"] in {"low", "medium", "high"}


def test_predict_batch_returns_200(client: TestClient) -> None:
    """POST /predict/batch scores multiple records and preserves order and count."""
    response = client.post(
        "/predict/batch",
        json={"records": [VALID_HIGH_RISK_PAYLOAD, VALID_LOW_RISK_PAYLOAD]},
    )
    assert response.status_code == 200

    body = response.json()
    assert body["count"] == 2
    assert body["model_version"] == "1.0.0"
    assert len(body["predictions"]) == 2
    assert (
        body["predictions"][0]["churn_probability"]
        > body["predictions"][1]["churn_probability"]
    )


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {},
        {**VALID_HIGH_RISK_PAYLOAD, "monthly_charges": -10.0},
        {**VALID_HIGH_RISK_PAYLOAD, "tenure_months": -1},
        {**VALID_HIGH_RISK_PAYLOAD, "usage_score": 150.0},
        {**VALID_HIGH_RISK_PAYLOAD, "contract_type": "   "},
        {**VALID_HIGH_RISK_PAYLOAD, "unexpected_field": "rejected"},
    ],
)
def test_predict_validation_errors_422(
    client: TestClient,
    invalid_payload: dict[str, Any],
) -> None:
    """Invalid payloads trigger Pydantic v2 422 validation errors."""
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_predict_batch_empty_records_422(client: TestClient) -> None:
    """Empty batch list violates min_length=1 and returns 422."""
    response = client.post("/predict/batch", json={"records": []})
    assert response.status_code == 422


def test_missing_model_returns_503(tmp_path: Path) -> None:
    """Service reports 503 degraded health and blocks inference if artifact is missing."""
    app = create_app(
        model_path=tmp_path / "missing.joblib",
        metrics_path=tmp_path / "missing.json",
    )
    with TestClient(app) as unready_client:
        health_resp = unready_client.get("/health")
        predict_resp = unready_client.post("/predict", json=VALID_HIGH_RISK_PAYLOAD)
        batch_resp = unready_client.post(
            "/predict/batch",
            json={"records": [VALID_HIGH_RISK_PAYLOAD]},
        )

    assert health_resp.status_code == 503
    assert health_resp.json()["status"] == "degraded"
    assert health_resp.json()["model_loaded"] is False
    assert predict_resp.status_code == 503
    assert batch_resp.status_code == 503
