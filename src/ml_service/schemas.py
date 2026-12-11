"""Pydantic v2 request and response schemas for churn inference endpoints."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from ml_service.pipeline import RiskTier


class CustomerFeatures(BaseModel):
    """Input payload describing a single customer account for churn scoring."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "tenure_months": 8,
                "monthly_charges": 89.5,
                "total_charges": 716.0,
                "support_tickets_90d": 3,
                "payment_failures_12m": 1,
                "usage_score": 41.2,
                "contract_type": "month-to-month",
                "plan_tier": "standard",
                "payment_method": "electronic_invoice",
                "region": "na",
            }
        },
    )

    tenure_months: int = Field(
        ...,
        ge=0,
        le=1200,
        description="Account tenure in whole months.",
    )
    monthly_charges: float = Field(
        ...,
        gt=0.0,
        le=100_000.0,
        allow_inf_nan=False,
        description="Recurring monthly charge in USD.",
    )
    total_charges: Optional[
        Annotated[
            float,
            Field(ge=0.0, le=10_000_000.0, allow_inf_nan=False),
        ]
    ] = Field(
        default=None,
        description="Cumulative charges to date; imputed if omitted.",
    )
    support_tickets_90d: int = Field(
        ...,
        ge=0,
        le=500,
        description="Number of support tickets opened over the last 90 days.",
    )
    payment_failures_12m: int = Field(
        ...,
        ge=0,
        le=100,
        description="Failed payment attempts over the last 12 months.",
    )
    usage_score: Optional[
        Annotated[
            float,
            Field(ge=0.0, le=100.0, allow_inf_nan=False),
        ]
    ] = Field(
        default=None,
        description="Product engagement score on a 0-100 scale; imputed if omitted.",
    )
    contract_type: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Billing contract cadence (e.g. month-to-month, one-year, two-year).",
    )
    plan_tier: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Subscription tier (e.g. basic, standard, enterprise).",
    )
    payment_method: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Primary payment instrument.",
    )
    region: Optional[
        Annotated[
            str,
            Field(min_length=1, max_length=64),
        ]
    ] = Field(
        default=None,
        description="Customer geographic region; imputed if omitted.",
    )


class BatchPredictionRequest(BaseModel):
    """Batch inference payload accepting 1 to 1000 customer feature records."""

    model_config = ConfigDict(extra="forbid")

    records: list[CustomerFeatures] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Non-empty list of customer records to score.",
    )


class PredictionResponse(BaseModel):
    """Single-record churn prediction response with probability and risk tier."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_churn: bool
    risk_tier: RiskTier
    model_version: str


class BatchPredictionResponse(BaseModel):
    """Batch prediction response preserving input record order."""

    predictions: list[PredictionResponse]
    count: int = Field(..., ge=1)
    model_version: str


class HealthResponse(BaseModel):
    """Service readiness and loaded model metadata."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    metrics: dict[str, float] | None = None
