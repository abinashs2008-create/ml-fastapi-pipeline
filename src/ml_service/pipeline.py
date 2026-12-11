"""Modular, leak-free scikit-learn preprocessing and classification pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_service.data import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

LOW_RISK_THRESHOLD = 0.35
HIGH_RISK_THRESHOLD = 0.70
DEFAULT_CLASSIFICATION_THRESHOLD = 0.50

RiskTier = Literal["low", "medium", "high"]


def build_preprocessor() -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(random_state: int = 42, c_reg: float = 1.0) -> Pipeline:
    """Create the end-to-end scikit-learn preprocessing and classifier pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    C=c_reg,
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )


def classify_risk_tier(probability: float) -> RiskTier:
    """Map predicted churn probability in [0, 1] to a discrete risk tier."""
    if probability < LOW_RISK_THRESHOLD:
        return "low"
    if probability < HIGH_RISK_THRESHOLD:
        return "medium"
    return "high"


def records_to_dataframe(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Normalize input feature dictionaries into the exact model DataFrame schema.

    Numeric columns are cast to float64 (`None` -> `np.nan`) and categorical columns
    are stored as `object` (`None`/NA -> `np.nan`) so inference matches training dtypes.
    """
    if not records:
        empty = pd.DataFrame(columns=FEATURE_COLUMNS)
        for col in NUMERIC_FEATURES:
            empty[col] = empty[col].astype("float64")
        for col in CATEGORICAL_FEATURES:
            empty[col] = empty[col].astype(object)
        return empty

    raw = pd.DataFrame.from_records(records)
    frame = pd.DataFrame(index=raw.index)

    for col in NUMERIC_FEATURES:
        if col in raw.columns:
            frame[col] = pd.to_numeric(raw[col], errors="coerce").astype("float64")
        else:
            frame[col] = np.nan

    for col in CATEGORICAL_FEATURES:
        if col in raw.columns:
            normalized = [
                np.nan if value is None or pd.isna(value) else str(value)
                for value in raw[col].tolist()
            ]
            frame[col] = pd.Series(normalized, index=raw.index, dtype=object)
        else:
            frame[col] = pd.Series(
                [np.nan] * len(raw), index=raw.index, dtype=object
            )

    return frame[FEATURE_COLUMNS]
