"""FastAPI inference service with lifespan artifact loading and health checks."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from ml_service import __version__
from ml_service.pipeline import (
    DEFAULT_CLASSIFICATION_THRESHOLD,
    classify_risk_tier,
    records_to_dataframe,
)
from ml_service.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("artifacts/model.joblib")
DEFAULT_METRICS_PATH = Path("artifacts/metrics.json")


def _load_artifacts(
    model_path: Path,
    metrics_path: Path,
) -> tuple[Any | None, dict[str, float] | None, str]:
    """Load the serialized scikit-learn pipeline and evaluation metrics if present."""
    if not model_path.exists():
        logger.warning("Model artifact not found at %s", model_path)
        return None, None, __version__

    model = joblib.load(model_path)
    metrics: dict[str, float] | None = None
    model_version = __version__

    if metrics_path.exists():
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            raw_metrics = payload.get("metrics")
            if isinstance(raw_metrics, dict):
                metrics = {str(k): float(v) for k, v in raw_metrics.items()}
            raw_version = payload.get("model_version")
            if isinstance(raw_version, str) and raw_version:
                model_version = raw_version
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Failed to parse metrics file %s: %s", metrics_path, exc)

    return model, metrics, model_version


def _require_model(request: Request) -> tuple[Any, str]:
    """Return the loaded model and version or raise HTTP 503 if unavailable."""
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact is not loaded. Run 'python -m ml_service.train' first.",
        )
    model_version = getattr(request.app.state, "model_version", __version__)
    return model, model_version


def _score_records(
    model: Any,
    model_version: str,
    records: Sequence[CustomerFeatures],
) -> list[PredictionResponse]:
    """Run vectorized churn probability inference and map outputs to response schemas."""
    frame = records_to_dataframe([record.model_dump() for record in records])
    probabilities = model.predict_proba(frame)[:, 1]
    return [
        PredictionResponse(
            churn_probability=round(float(prob), 6),
            predicted_churn=bool(float(prob) >= DEFAULT_CLASSIFICATION_THRESHOLD),
            risk_tier=classify_risk_tier(float(prob)),
            model_version=model_version,
        )
        for prob in probabilities
    ]


def create_app(
    model_path: Path | None = None,
    metrics_path: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI application with clean lifespan model loading."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        resolved_model_path = (
            Path(model_path)
            if model_path is not None
            else Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
        )
        resolved_metrics_path = (
            Path(metrics_path)
            if metrics_path is not None
            else Path(os.getenv("METRICS_PATH", str(DEFAULT_METRICS_PATH)))
        )
        model, metrics, model_version = _load_artifacts(
            resolved_model_path,
            resolved_metrics_path,
        )
        fastapi_app.state.model = model
        fastapi_app.state.metrics = metrics
        fastapi_app.state.model_version = model_version
        try:
            yield
        finally:
            fastapi_app.state.model = None
            fastapi_app.state.metrics = None

    application = FastAPI(
        title="Customer Churn Risk ML Service",
        version=__version__,
        description="Production-style FastAPI microservice serving a leak-free scikit-learn churn pipeline.",
        lifespan=lifespan,
    )

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse}},
        tags=["operations"],
    )
    async def health(request: Request) -> HealthResponse | JSONResponse:
        model_loaded = getattr(request.app.state, "model", None) is not None
        payload = HealthResponse(
            status="healthy" if model_loaded else "degraded",
            model_loaded=model_loaded,
            model_version=getattr(request.app.state, "model_version", None),
            metrics=getattr(request.app.state, "metrics", None),
        )
        if not model_loaded:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )
        return payload

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["inference"],
    )
    async def predict(
        payload: CustomerFeatures,
        request: Request,
    ) -> PredictionResponse:
        model, model_version = _require_model(request)
        return _score_records(model, model_version, [payload])[0]

    @application.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["inference"],
    )
    async def predict_batch(
        payload: BatchPredictionRequest,
        request: Request,
    ) -> BatchPredictionResponse:
        model, model_version = _require_model(request)
        predictions = _score_records(model, model_version, payload.records)
        return BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions),
            model_version=model_version,
        )

    return application


app = create_app()
