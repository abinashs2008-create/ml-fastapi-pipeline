# Implementation Plan: Applied ML Customer Churn Microservice

## Goal Description

Build a self-contained, production-style Applied ML microservice repository in `c:\abinash_work\git\ml-fastapi-pipeline` implementing a leak-free `scikit-learn` training pipeline on a deterministic tabular customer churn dataset, a Pydantic v2 + FastAPI inference service with lifespan model loading, a slim non-root Docker image, an offline `pytest` verification suite, a Python 3.11 GitHub Actions CI workflow, and a portfolio-ready `README.md`.

### Target Repository Layout

```text
ml-fastapi-pipeline/
├── .github/
│   └── workflows/
│       └── ci.yml
├── src/
│   └── ml_service/
│       ├── __init__.py
│       ├── data.py
│       ├── pipeline.py
│       ├── train.py
│       ├── schemas.py
│       └── app.py
├── tests/
│   ├── test_pipeline.py
│   └── test_api.py
├── .dockerignore
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── README.md
```

### Architecture Overview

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

---

## User Review Required

> [!IMPORTANT]
> **Windows Environment Constraint & Verification Scope**
> Python, Docker, and Git are not installed on this Windows machine, and per your constraint **Python will not be installed**. Once approved, all source files will be created and statically reviewed (syntax, imports, Pydantic v2 types, `pyproject.toml` path configuration, and Dockerfile/CI specs), while live execution of `py_compile`, `pytest`, and container builds will run in GitHub Actions CI (or any Linux/container environment with Python 3.11).

Please confirm or adjust these design choices before execution:

1. **Baseline Classifier (`LogisticRegression`)**: Paired with `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`, `LogisticRegression(max_iter=1000)` directly leverages feature scaling, trains deterministically in milliseconds without external downloads, outputs well-calibrated probabilities, and keeps the serialized `model.joblib` tiny.
2. **Risk Tier Thresholds**: Predictions map `churn_probability` to `"low"` (`< 0.35`), `"medium"` (`0.35 <= p < 0.70`), and `"high"` (`>= 0.70`), with `predicted_churn = churn_probability >= 0.50`.
3. **API Missing/Unknown Value Policy**:
   - Required core fields (`tenure_months`, `monthly_charges`, `support_tickets_90d`, `payment_failures_12m`, `contract_type`, `plan_tier`, `payment_method`) are validated strictly; invalid types, out-of-bounds numbers, empty strings, `NaN`/`Inf`, extra unexpected fields (`extra="forbid"`), or empty batch payloads trigger HTTP `422`.
   - Optional fields (`total_charges`, `usage_score`, `region`) accept `None` so the API exercises the pipeline's `SimpleImputer` end-to-end, and categorical fields accept non-empty strings so `OneHotEncoder(handle_unknown="ignore")` handles new categories gracefully without 500 errors.
4. **Startup Behavior Without Artifact**: The `Dockerfile` runs `python -m ml_service.train` during image build so the container starts immediately with a baked-in `artifacts/model.joblib` and `artifacts/metrics.json`. If the API starts locally without a pre-trained artifact, `GET /health` and `POST /predict*` return HTTP `503` with a clear message instead of crashing at import time.
5. **Single Lightweight `requirements.txt`**: Keeping runtime (`numpy`, `pandas`, `scikit-learn`, `joblib`, `fastapi`, `pydantic`, `uvicorn`) and test (`pytest`, `httpx`) dependencies in one lightweight `requirements.txt` lets both `pip install -r requirements.txt && python -m pytest -v` (in CI) and `Dockerfile` share a single dependency manifest and pip cache key.

---

## Proposed Changes

### Project Configuration & Dependencies

#### [NEW] [pyproject.toml](file:///c:/abinash_work/git/ml-fastapi-pipeline/pyproject.toml)
Configures package metadata, `setuptools` source discovery under `src/`, and `pytest` `pythonpath = ["src"]` so `python -m pytest -v` resolves `ml_service` cleanly without requiring an editable install first.

```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "ml-fastapi-pipeline"
version = "0.1.0"
description = "Production-style tabular churn risk ML pipeline and FastAPI microservice"
readme = "README.md"
requires-python = ">=3.11"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
addopts = "-ra"
```

#### [NEW] [requirements.txt](file:///c:/abinash_work/git/ml-fastapi-pipeline/requirements.txt)
Strictly open-source, lightweight, Python 3.11-compatible version ranges (including `fastapi>=0.115.6` for `httpx>=0.27,<0.29` `TestClient` compatibility):

```text
numpy>=1.26.4,<2.3.0
pandas>=2.2.0,<2.4.0
scikit-learn>=1.5.0,<1.7.0
joblib>=1.4.0,<1.6.0
fastapi>=0.115.6,<0.120.0
pydantic>=2.7.0,<3.0.0
uvicorn>=0.30.0,<0.36.0
httpx>=0.27.0,<0.29.0
pytest>=8.0.0,<9.0.0
```

---

### ML Dataset, Pipeline & Training

#### [NEW] [__init__.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/__init__.py)
Exports package version (`__version__ = "1.0.0"`).

#### [NEW] [data.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/data.py)
Implements deterministic synthetic tabular churn risk data generation with zero external downloads:
- Defines canonical feature constants:
  - `NUMERIC_FEATURES`: `["tenure_months", "monthly_charges", "total_charges", "support_tickets_90d", "payment_failures_12m", "usage_score"]`
  - `CATEGORICAL_FEATURES`: `["contract_type", "plan_tier", "payment_method", "region"]`
  - `FEATURE_COLUMNS = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]`
- `generate_churn_dataset(n_samples: int = 2500, random_state: int = 42, missing_rate: float = 0.03) -> tuple[pd.DataFrame, pd.Series]`:
  - Uses `np.random.default_rng(random_state)` to generate realistic correlated customer attributes and latent log-odds churn targets.
  - Injects deterministic `np.nan` values in numeric (`float64`) columns and `None` in categorical (`object`) columns at `missing_rate` so imputation is genuinely exercised.

#### [NEW] [pipeline.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/pipeline.py)
Builds the leak-free preprocessing and classification pipeline plus inference normalization helpers:
- `build_preprocessor() -> ColumnTransformer`:
  - Numeric branch: `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])`
  - Categorical branch: `Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])`
- `build_pipeline(random_state: int = 42, c_reg: float = 1.0) -> Pipeline`:
  - Combines `("preprocessor", build_preprocessor())` and `("classifier", LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs", random_state=random_state))`.
- `classify_risk_tier(probability: float) -> Literal["low", "medium", "high"]`.
- `records_to_dataframe(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame`:
  - Normalizes request records into `FEATURE_COLUMNS` order with `float64` numeric columns (`None` coerced to `np.nan`) and `object` categorical columns so training and inference schemas match exactly.

#### [NEW] [train.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/train.py)
Implements leak-free training, evaluation, and artifact serialization:
- `train_and_evaluate(output_dir: Path = Path("artifacts"), n_samples: int = 2500, test_size: float = 0.2, random_state: int = 42, model_version: str = "1.0.0") -> dict[str, Any]`:
  1. Generates `(X, y)` via `generate_churn_dataset`.
  2. Performs `train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)` **prior** to any fitting.
  3. Fits `build_pipeline(random_state=random_state)` strictly on `(X_train, y_train)`.
  4. Evaluates on `X_test` computing `roc_auc`, `f1`, `precision`, and `recall`.
  5. Writes `output_dir / "model.joblib"` (the fitted `Pipeline`) and `output_dir / "metrics.json"` (metrics, dataset split summary, `model_version`, and UTC timestamp).
- CLI entrypoint (`python -m ml_service.train --output-dir artifacts --n-samples 2500 --random-state 42`).

---

### FastAPI Inference Service

#### [NEW] [schemas.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/schemas.py)
Pydantic v2 models using `ConfigDict`:
- `CustomerFeatures`: strict field validation (`ge`/`gt`/`le`, `allow_inf_nan=False`, `min_length=1`, `str_strip_whitespace=True`, `extra="forbid"`), with optional nullable fields (`total_charges`, `usage_score`, `region`) defaulting to `None`.
- `BatchPredictionRequest`: `records: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)`, `extra="forbid"`.
- `PredictionResponse`: `churn_probability`, `predicted_churn`, `risk_tier`, `model_version`.
- `BatchPredictionResponse`: `predictions`, `count`, `model_version`.
- `HealthResponse`: `status` (`"healthy"` or `"degraded"`), `model_loaded`, `model_version`, `metrics`.

#### [NEW] [app.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/app.py)
FastAPI application with clean lifespan management and dependency-injectable `create_app`:
- `create_app(model_path: Path | None = None, metrics_path: Path | None = None) -> FastAPI`
  - Uses `@asynccontextmanager async def lifespan(app: FastAPI)` to load `model.joblib` and `metrics.json` from `MODEL_PATH` / `METRICS_PATH` env vars (or defaults `artifacts/model.joblib` & `artifacts/metrics.json`) into `app.state`, and clears them cleanly on shutdown.
  - `GET /health`: returns `200` with `HealthResponse(status="healthy", ...)` when loaded, or `503` with `status="degraded", model_loaded=False` when missing.
  - `POST /predict`: converts single `CustomerFeatures` via `records_to_dataframe`, computes `predict_proba`, returns `PredictionResponse` (or `503` if model not loaded).
  - `POST /predict/batch`: scores batch of `CustomerFeatures` in a single vectorized DataFrame call, returns `BatchPredictionResponse`.
- Module-level `app = create_app()` for `uvicorn ml_service.app:app`.

---

### Containerization

#### [NEW] [Dockerfile](file:///c:/abinash_work/git/ml-fastapi-pipeline/Dockerfile)
Production-ready slim multi-layer Dockerfile:
- `FROM python:3.11-slim`
- `ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app/src`
- Installs `requirements.txt` first for optimal Docker layer caching.
- Creates non-root system user `appuser` (`uid 1001`).
- Copies `src/` and `pyproject.toml`, runs `python -m ml_service.train --output-dir /app/artifacts` so the model and metrics artifacts are deterministically pre-built in the image, and runs `chown -R appuser:appgroup /app`.
- Switches to `USER appuser`, exposes `8000`, defines a zero-dependency Python `HEALTHCHECK` against `http://127.0.0.1:8000/health`, and launches `CMD ["uvicorn", "ml_service.app:app", "--host", "0.0.0.0", "--port", "8000"]`.

#### [NEW] [.dockerignore](file:///c:/abinash_work/git/ml-fastapi-pipeline/.dockerignore)
Excludes `.git/`, `.github/`, `tests/`, `artifacts/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.venv/`, `venv/`, `.env`, `README.md`, and local IDE/OS files to keep image build context minimal and clean.

---

### Offline Pytest Suite & CI

#### [NEW] [test_pipeline.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/tests/test_pipeline.py)
Tests:
- `test_no_train_test_leakage`: Proves `SimpleImputer.statistics_`, `StandardScaler.mean_`/`scale_`, `OneHotEncoder.categories_`, and probe predictions remain identical regardless of extreme outliers or unseen categories present in `X_test`.
- `test_unseen_categories_handled`: Verifies inference succeeds with valid bounded probabilities when all categorical columns hold unseen labels.
- `test_nan_and_none_handling`: Verifies inference succeeds on rows containing `np.nan` and `None` (including an all-missing row).
- `test_train_and_evaluate_saves_artifacts`: Runs `train_and_evaluate(output_dir=tmp_path)`, verifies `model.joblib` loads and predicts cleanly, and verifies `metrics.json` reports `roc_auc`, `f1`, `precision`, and `recall` in `[0.0, 1.0]` with `roc_auc > 0.75`.

#### [NEW] [test_api.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/tests/test_api.py)
Tests using FastAPI `TestClient`:
- `test_health_200`: Checks `GET /health` returns 200, `model_loaded: True`, and evaluation metrics.
- `test_predict_200`: Checks `POST /predict` returns 200 with valid `churn_probability`, `predicted_churn`, `risk_tier`, and `model_version`.
- `test_predict_optional_nulls_and_unseen_category_200`: Verifies `None` optional fields + unseen categorical value still succeed end-to-end with 200.
- `test_predict_batch_200`: Checks `POST /predict/batch` returns 200 with matching `count` and predictions list.
- `test_predict_validation_422`: Parametrized checks for missing required fields, negative `monthly_charges`, out-of-range `usage_score`, blank string category, and unknown extra field returning 422.
- `test_predict_batch_empty_422`: Empty `records: []` returns 422.
- `test_missing_model_returns_503`: Missing artifact path returns `503` on `/health` and `/predict`.

#### [NEW] [.github/workflows/ci.yml](file:///c:/abinash_work/git/ml-fastapi-pipeline/.github/workflows/ci.yml)
GitHub Actions workflow triggered on `push` and `pull_request` to `main`:
- `runs-on: ubuntu-latest`
- `timeout-minutes: 5`
- Uses `actions/checkout@v4` and `actions/setup-python@v5` (`python-version: "3.11"`, `cache: "pip"`, `cache-dependency-path: "requirements.txt"`)
- Installs `requirements.txt`
- Runs `python -m py_compile src/ml_service/*.py tests/*.py`
- Runs `python -m pytest -v`

---

### Documentation

#### [MODIFY] [README.md](file:///c:/abinash_work/git/ml-fastapi-pipeline/README.md)
Replaces the placeholder header with a clean portfolio README featuring:
- Overview and project structure
- Mermaid architecture diagram (`flowchart LR`)
- Quickstart (local Python 3.11 & Docker build/run commands)
- `curl` examples for `GET /health`, `POST /predict`, and `POST /predict/batch` with sample JSON responses
- Engineering & ML design notes (leakage prevention, imputation/encoding consistency, Pydantic v2 contract, container security, CI verification)

---

## Verification Plan

### Automated Tests (CI / Linux / Docker)
Once pushed to GitHub (or run inside a Python 3.11 / Docker environment), the full verification commands are:
```bash
python -m pip install -r requirements.txt
python -m py_compile src/ml_service/*.py tests/*.py
python -m pytest -v
```
And for container build + runtime verification on a machine with Docker:
```bash
docker build -t ml-fastapi-pipeline:local .
docker run --rm -d -p 8000:8000 --name ml-service ml-fastapi-pipeline:local
curl -s http://localhost:8000/health
docker stop ml-service
```

### Static Verification (On This Windows Machine)
Because Python, Docker, and Git will not be installed on this Windows host, local verification after creating all files will consist of reading back and cross-checking:
1. All module imports, symbol names, and `FEATURE_COLUMNS` consistency across `data.py`, `pipeline.py`, `train.py`, `schemas.py`, `app.py`, and `tests/`.
2. Pydantic v2 configuration (`ConfigDict`, `Field`, `allow_inf_nan=False`), FastAPI `lifespan` cleanup, and `TestClient` context-manager usage.
3. `Dockerfile` non-root user permissions, build-time training step, and `.dockerignore` exclusions.
4. `.github/workflows/ci.yml` syntax, `python-version: "3.11"`, `cache: "pip"`, `timeout-minutes: 5`, `py_compile`, and `python -m pytest -v`.
