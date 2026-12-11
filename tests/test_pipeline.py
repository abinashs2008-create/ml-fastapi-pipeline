"""Offline unit tests for data generation, leak-free preprocessing, and training."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ml_service.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    generate_churn_dataset,
)
from ml_service.pipeline import (
    build_pipeline,
    classify_risk_tier,
    records_to_dataframe,
)
from ml_service.train import train_and_evaluate


def test_no_train_test_leakage() -> None:
    """Preprocessor statistics must be learned strictly from X_train, never X_test."""
    features, target = generate_churn_dataset(n_samples=600, random_state=42)
    x_train, x_test, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.25,
        stratify=target,
        random_state=42,
    )

    # Inject extreme values and an unseen category into x_test to verify isolation.
    x_test_perturbed = x_test.copy()
    x_test_perturbed["monthly_charges"] = 1_000_000.0
    x_test_perturbed["tenure_months"] = 500_000.0
    x_test_perturbed["contract_type"] = "extreme_test_only_category"

    pipeline = build_pipeline(random_state=42)
    pipeline.fit(x_train, y_train)

    preprocessor = pipeline.named_steps["preprocessor"]
    num_pipe = preprocessor.named_transformers_["num"]
    cat_pipe = preprocessor.named_transformers_["cat"]

    fitted_medians = num_pipe.named_steps["imputer"].statistics_
    expected_train_medians = x_train[NUMERIC_FEATURES].median(skipna=True).to_numpy()
    assert np.allclose(fitted_medians, expected_train_medians)

    imputed_train_num = x_train[NUMERIC_FEATURES].fillna(
        pd.Series(expected_train_medians, index=NUMERIC_FEATURES)
    )
    fitted_means = num_pipe.named_steps["scaler"].mean_
    expected_train_means = imputed_train_num.mean().to_numpy()
    assert np.allclose(fitted_means, expected_train_means)

    combined = pd.concat([x_train[NUMERIC_FEATURES], x_test_perturbed[NUMERIC_FEATURES]])
    assert not np.allclose(fitted_means, combined.mean().to_numpy())

    learned_categories = cat_pipe.named_steps["encoder"].categories_
    for category_array in learned_categories:
        assert "extreme_test_only_category" not in category_array.tolist()


def test_unseen_categories_handled() -> None:
    """OneHotEncoder(handle_unknown='ignore') scores unseen labels without error."""
    features, target = generate_churn_dataset(n_samples=400, random_state=7)
    x_train, _, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=7,
    )
    pipeline = build_pipeline(random_state=7)
    pipeline.fit(x_train, y_train)

    unseen_df = records_to_dataframe(
        [
            {
                "tenure_months": 14,
                "monthly_charges": 75.0,
                "total_charges": 1050.0,
                "support_tickets_90d": 2,
                "payment_failures_12m": 0,
                "usage_score": 55.0,
                "contract_type": "crypto-lifetime",
                "plan_tier": "ultra-vip",
                "payment_method": "barter",
                "region": "antarctica",
            }
        ]
    )

    probs = pipeline.predict_proba(unseen_df)[:, 1]
    assert probs.shape == (1,)
    assert np.isfinite(probs[0])
    assert 0.0 <= float(probs[0]) <= 1.0


def test_nan_and_none_handling() -> None:
    """SimpleImputer handles partial and all-missing NaN/None inference rows."""
    features, target = generate_churn_dataset(n_samples=400, random_state=11)
    x_train, _, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=11,
    )
    pipeline = build_pipeline(random_state=11)
    pipeline.fit(x_train, y_train)

    raw_missing_df = pd.DataFrame(
        [
            {
                "tenure_months": np.nan,
                "monthly_charges": 65.0,
                "total_charges": np.nan,
                "support_tickets_90d": 1.0,
                "payment_failures_12m": np.nan,
                "usage_score": 58.5,
                "contract_type": None,
                "plan_tier": "standard",
                "payment_method": np.nan,
                "region": None,
            },
            {col: np.nan for col in FEATURE_COLUMNS},
        ]
    )[FEATURE_COLUMNS]

    for col in CATEGORICAL_FEATURES:
        raw_missing_df[col] = raw_missing_df[col].astype(object)

    probs = pipeline.predict_proba(raw_missing_df)[:, 1]
    assert probs.shape == (2,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_risk_tier_boundaries() -> None:
    """Verify low/medium/high risk tier threshold mapping."""
    assert classify_risk_tier(0.0) == "low"
    assert classify_risk_tier(0.349) == "low"
    assert classify_risk_tier(0.35) == "medium"
    assert classify_risk_tier(0.699) == "medium"
    assert classify_risk_tier(0.70) == "high"
    assert classify_risk_tier(1.0) == "high"


def test_train_and_evaluate_saves_artifacts(tmp_path: Path) -> None:
    """Training writes reproducible model.joblib and metrics.json artifacts."""
    summary = train_and_evaluate(output_dir=tmp_path, n_samples=600, random_state=42)

    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    assert model_path.is_file()
    assert metrics_path.is_file()

    loaded_pipeline = joblib.load(model_path)
    sample_df = records_to_dataframe(
        [
            {
                "tenure_months": 4,
                "monthly_charges": 115.0,
                "total_charges": 460.0,
                "support_tickets_90d": 4,
                "payment_failures_12m": 2,
                "usage_score": 25.0,
                "contract_type": "month-to-month",
                "plan_tier": "basic",
                "payment_method": "electronic_invoice",
                "region": "na",
            }
        ]
    )
    prob = float(loaded_pipeline.predict_proba(sample_df)[0, 1])
    assert 0.0 <= prob <= 1.0

    saved_report = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = saved_report["metrics"]
    assert set(metrics.keys()) == {"roc_auc", "f1", "precision", "recall"}
    for value in metrics.values():
        assert 0.0 <= value <= 1.0
    assert metrics["roc_auc"] > 0.75
    assert summary["metrics"] == metrics
