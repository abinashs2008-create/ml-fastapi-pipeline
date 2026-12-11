"""Offline training CLI and evaluation artifact builder."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from ml_service import __version__
from ml_service.data import generate_churn_dataset
from ml_service.pipeline import DEFAULT_CLASSIFICATION_THRESHOLD, build_pipeline

DEFAULT_OUTPUT_DIR = Path("artifacts")


def train_and_evaluate(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_samples: int = 2500,
    test_size: float = 0.2,
    random_state: int = 42,
    model_version: str = __version__,
) -> dict[str, Any]:
    """Train the leak-free pipeline, evaluate on holdout test split, and save artifacts."""
    features, target = generate_churn_dataset(
        n_samples=n_samples,
        random_state=random_state,
    )

    # Split raw data strictly before fitting preprocessing to prevent train/test leakage.
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(x_train, y_train)

    y_prob = pipeline.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= DEFAULT_CLASSIFICATION_THRESHOLD).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 6),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 6),
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model_path = output_path / "model.joblib"
    metrics_path = output_path / "metrics.json"

    joblib.dump(pipeline, model_path)

    report: dict[str, Any] = {
        "model_version": model_version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "n_samples": int(n_samples),
            "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)),
            "positive_rate": round(float(target.mean()), 6),
            "random_state": int(random_state),
        },
        "metrics": metrics,
    }
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        **report,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train churn risk pipeline and save model + evaluation metrics."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where model.joblib and metrics.json will be saved.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=2500,
        help="Number of deterministic synthetic samples to generate.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data held out for evaluation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for training and artifact generation."""
    args = _parse_args()
    summary = train_and_evaluate(
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
