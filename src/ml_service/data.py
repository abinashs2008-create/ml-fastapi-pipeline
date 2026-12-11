"""Deterministic synthetic tabular customer churn dataset generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURES: list[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets_90d",
    "payment_failures_12m",
    "usage_score",
]

CATEGORICAL_FEATURES: list[str] = [
    "contract_type",
    "plan_tier",
    "payment_method",
    "region",
]

FEATURE_COLUMNS: list[str] = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
TARGET_COLUMN = "churn"


def generate_churn_dataset(
    n_samples: int = 2500,
    random_state: int = 42,
    missing_rate: float = 0.03,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a realistic deterministic tabular churn dataset with controlled missingness.

    No network access or external downloads are required. Missing values (`np.nan`)
    are injected deterministically after target generation so `SimpleImputer` is
    exercised cleanly during training and evaluation.
    """
    if n_samples < 20:
        raise ValueError("n_samples must be at least 20 for stratified splitting.")
    if not 0.0 <= missing_rate < 1.0:
        raise ValueError("missing_rate must be in the interval [0.0, 1.0).")

    rng = np.random.default_rng(random_state)

    contract_type = rng.choice(
        ["month-to-month", "one-year", "two-year"],
        size=n_samples,
        p=[0.52, 0.28, 0.20],
    )
    plan_tier = rng.choice(
        ["basic", "standard", "enterprise"],
        size=n_samples,
        p=[0.40, 0.40, 0.20],
    )
    payment_method = rng.choice(
        ["credit_card", "bank_transfer", "electronic_invoice"],
        size=n_samples,
        p=[0.45, 0.30, 0.25],
    )
    region = rng.choice(
        ["na", "eu", "apac", "latam"],
        size=n_samples,
        p=[0.42, 0.28, 0.20, 0.10],
    )

    base_tenure = np.where(
        contract_type == "two-year",
        40.0,
        np.where(contract_type == "one-year", 24.0, 12.0),
    )
    tenure_months = np.clip(
        np.round(base_tenure + rng.normal(0.0, 12.0, size=n_samples)),
        1.0,
        72.0,
    ).astype(float)

    base_charge = np.where(
        plan_tier == "enterprise",
        130.0,
        np.where(plan_tier == "standard", 70.0, 35.0),
    )
    monthly_charges = np.round(
        np.clip(base_charge + rng.normal(0.0, 12.0, size=n_samples), 15.0, 250.0),
        2,
    )
    total_charges = np.round(
        np.maximum(
            monthly_charges * tenure_months + rng.normal(0.0, 30.0, size=n_samples),
            monthly_charges,
        ),
        2,
    )

    ticket_rate = np.where(contract_type == "month-to-month", 1.7, 0.9)
    support_tickets_90d = rng.poisson(lam=ticket_rate, size=n_samples).astype(float)

    failure_rate = np.where(payment_method == "electronic_invoice", 0.75, 0.30)
    payment_failures_12m = rng.poisson(lam=failure_rate, size=n_samples).astype(float)

    usage_score = np.round(
        np.clip(rng.normal(62.0, 18.0, size=n_samples), 0.0, 100.0),
        2,
    )

    logits = (
        -1.15
        + np.where(
            contract_type == "month-to-month",
            1.35,
            np.where(contract_type == "one-year", 0.15, -0.95),
        )
        + np.where(
            plan_tier == "basic",
            0.35,
            np.where(plan_tier == "standard", 0.0, -0.45),
        )
        + np.where(payment_method == "electronic_invoice", 0.45, 0.0)
        - 0.032 * tenure_months
        + 0.015 * (monthly_charges - 65.0)
        + 0.42 * support_tickets_90d
        + 0.75 * payment_failures_12m
        - 0.032 * (usage_score - 50.0)
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    target = pd.Series(
        rng.binomial(1, probabilities),
        name=TARGET_COLUMN,
        dtype=int,
    )

    features = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets_90d": support_tickets_90d,
            "payment_failures_12m": payment_failures_12m,
            "usage_score": usage_score,
            "contract_type": pd.Series(contract_type, dtype=object),
            "plan_tier": pd.Series(plan_tier, dtype=object),
            "payment_method": pd.Series(payment_method, dtype=object),
            "region": pd.Series(region, dtype=object),
        }
    )[FEATURE_COLUMNS]

    if missing_rate > 0.0:
        for col in FEATURE_COLUMNS:
            mask = rng.random(n_samples) < missing_rate
            if mask.any():
                features.loc[mask, col] = np.nan

    return features, target
