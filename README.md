# Customer Churn Risk ML Microservice (`ml-fastapi-pipeline`)

Production-style Applied ML microservice featuring a leak-free `scikit-learn` training pipeline, deterministic synthetic churn dataset, Pydantic v2 + FastAPI inference API with lifespan artifact loading, slim non-root Docker packaging, an offline `pytest` verification suite, and Python 3.11 GitHub Actions CI.

## Architecture

```mermaid
flowchart LR
    D["Deterministic Churn Generator (data.py)"] --> S["Stratified Train/Test Split"]
    S -->|"X_train, y_train"| P["ColumnTransformer + LogisticRegression (pipeline.py)"]
    S -->|"X_test, y_test"| E["Evaluation Metrics (ROC-AUC, F1, Precision, Recall)"]
    P --> E
    P -->|"joblib.dump"| M["artifacts/model.joblib"]
    E -->|"json.dump"| J["artifacts/metrics.json"]
    M -->|"FastAPI Lifespan"| A["FastAPI Service (app.py)"]
    J -->|"FastAPI Lifespan"| A
    C["Client JSON Request"] -->|"Pydantic v2 Validation"| A
    A -->|"GET /health"| H["Health + Metrics Status"]
    A -->|"POST /predict & /predict/batch"| R["Churn Probability + Risk Tier"]
```

## Project Structure

```text
ml-fastapi-pipeline/
├── .github/
│   └── workflows/
│       └── ci.yml           # Python 3.11 CI: py_compile + offline pytest
├── src/
│   └── ml_service/
│       ├── __init__.py
│       ├── data.py          # Deterministic churn dataset generator + feature schema
│       ├── pipeline.py      # ColumnTransformer + LogisticRegression + risk tier logic
│       ├── train.py         # Leak-free split/fit/eval CLI writing model.joblib & metrics.json
│       ├── schemas.py       # Pydantic v2 strict request/response contracts
│       └── app.py           # FastAPI app factory with lifespan loading & /health, /predict*
├── tests/
│   ├── test_pipeline.py     # Leakage isolation, unseen categories, NaNs, artifact generation
│   └── test_api.py          # TestClient 200, 422 validation, and 503 readiness checks
├── .dockerignore
├── .gitignore
├── Dockerfile               # Slim Python 3.11 non-root container pre-baking trained artifacts
├── pyproject.toml           # Source package layout and pytest pythonpath=["src"]
└── requirements.txt         # Lightweight open-source dependencies
```

## Quickstart

### 1. Local Python 3.11+ Environment

```bash
python -m venv .venv
source .venv/bin/activate  # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Train model and generate artifacts/model.joblib + artifacts/metrics.json
PYTHONPATH=src python -m ml_service.train
# PowerShell: $env:PYTHONPATH="src"; python -m ml_service.train

# Launch FastAPI inference server
PYTHONPATH=src uvicorn ml_service.app:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

### 2. Docker (Slim Non-Root Production Image)

The `Dockerfile` trains deterministic artifacts during the image build step, drops root privileges to `appuser`, and exposes port `8000`:

```bash
docker build -t ml-fastapi-pipeline:latest .
docker run --rm -p 8000:8000 ml-fastapi-pipeline:latest
```

## API Usage (`curl` Examples)

### Health & Readiness (`GET /health`)

```bash
curl -s http://localhost:8000/health
```

Example response (`200 OK`, illustrative values):

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "1.0.0",
  "metrics": {
    "roc_auc": 0.874211,
    "f1": 0.691525,
    "precision": 0.728571,
    "recall": 0.658065
  }
}
```

### Single Prediction (`POST /predict`)

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 6,
    "monthly_charges": 94.5,
    "total_charges": 567.0,
    "support_tickets_90d": 3,
    "payment_failures_12m": 1,
    "usage_score": 32.5,
    "contract_type": "month-to-month",
    "plan_tier": "basic",
    "payment_method": "electronic_invoice",
    "region": "na"
  }'
```

Example response (`200 OK`, illustrative values):

```json
{
  "churn_probability": 0.784312,
  "predicted_churn": true,
  "risk_tier": "high",
  "model_version": "1.0.0"
}
```

### Batch Prediction (`POST /predict/batch`)

```bash
curl -s -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {
        "tenure_months": 6,
        "monthly_charges": 94.5,
        "total_charges": null,
        "support_tickets_90d": 3,
        "payment_failures_12m": 1,
        "usage_score": null,
        "contract_type": "month-to-month",
        "plan_tier": "basic",
        "payment_method": "electronic_invoice",
        "region": null
      },
      {
        "tenure_months": 48,
        "monthly_charges": 62.0,
        "total_charges": 2976.0,
        "support_tickets_90d": 0,
        "payment_failures_12m": 0,
        "usage_score": 86.0,
        "contract_type": "two-year",
        "plan_tier": "enterprise",
        "payment_method": "credit_card",
        "region": "eu"
      }
    ]
  }'
```

## Verification & CI

Run syntax checks and the completely offline `pytest` suite:

```bash
python -m py_compile src/ml_service/*.py tests/*.py
python -m pytest -v
```

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs both checks automatically on `push` and `pull_request` to `main` using Python 3.11 with pip caching and a 5-minute timeout.

## Design Notes

- **Zero Train/Test Leakage**: `train_test_split(..., stratify=target)` executes before any preprocessing; `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` reside inside a single `scikit-learn` `Pipeline` fitted strictly on `X_train`.
- **Training/Serving Schema Parity**: `records_to_dataframe` enforces identical column ordering and dtypes (`float64` numeric columns with `np.nan` and `object` categorical columns) across training, unit tests, and FastAPI scoring.
- **Graceful Handling of Unseen Data**: `OneHotEncoder(handle_unknown="ignore")` absorbs unseen upstream category labels without failing requests, while `SimpleImputer` fills missing optional attributes (`total_charges`, `usage_score`, `region`).
- **Strict Input Contracts**: Pydantic v2 `ConfigDict(extra="forbid", str_strip_whitespace=True)` combined with numeric range bounds and `allow_inf_nan=False` rejects malformed or out-of-range payloads with HTTP `422`.
- **Calibrated Baseline & Risk Tiers**: `LogisticRegression` pairs naturally with `StandardScaler` + `OneHotEncoder`, trains deterministically in milliseconds with zero external downloads, and maps probabilities to `"low"` (`< 0.35`), `"medium"` (`0.35–0.70`), and `"high"` (`>= 0.70`) risk tiers.
- **Operational Hygiene**: FastAPI `lifespan` loads artifacts once at startup, `GET /health` returns `503` if the artifact is missing, and the `Dockerfile` runs under a dedicated non-root `appuser` with a zero-dependency Python healthcheck.
