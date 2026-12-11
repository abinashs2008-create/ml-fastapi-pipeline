# Walkthrough: `ml-fastapi-pipeline` Implementation

## Changes Made

### Project Configuration & Ignores
- [pyproject.toml](file:///c:/abinash_work/git/ml-fastapi-pipeline/pyproject.toml): Defined PEP 621 project metadata (`requires-python = ">=3.11"`), `setuptools` `src/` package discovery, and `[tool.pytest.ini_options]` with `pythonpath = ["src"]` and `testpaths = ["tests"]`.
- [requirements.txt](file:///c:/abinash_work/git/ml-fastapi-pipeline/requirements.txt): Added lightweight open-source dependencies with broad Python 3.11 pre-built wheel compatibility (`numpy>=1.26.4,<3.0.0`, `pandas>=2.2.0,<3.0.0`, `scikit-learn>=1.5.0,<2.0.0`, `joblib>=1.4.0,<2.0.0`, `fastapi>=0.115.6,<1.0.0`, `pydantic>=2.7.0,<3.0.0`, `uvicorn>=0.30.0,<1.0.0`, `httpx>=0.27.0,<1.0.0`, `pytest>=8.0.0,<10.0.0`).
- [.gitignore](file:///c:/abinash_work/git/ml-fastapi-pipeline/.gitignore): Configured ignores for `artifacts/`, `__pycache__/`, `.pytest_cache/`, `.venv/`, `*.py[cod]`, build artifacts, and editor/OS metadata.

### ML Pipeline & Training
- [__init__.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/__init__.py): Defined package version `1.0.0`.
- [data.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/data.py): Implemented `generate_churn_dataset` (deterministic NumPy RNG, zero external downloads, 6 numeric + 4 categorical features, synthetic log-odds churn target, and controlled `np.nan` missingness) along with `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `FEATURE_COLUMNS`, and `TARGET_COLUMN`.
- [pipeline.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/pipeline.py): Implemented `build_preprocessor` (`ColumnTransformer` with `SimpleImputer(strategy="median")` + `StandardScaler` for numeric columns and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for categorical columns), `build_pipeline` (`LogisticRegression`), `classify_risk_tier` (`low` `< 0.35`, `medium` `0.35–0.70`, `high` `>= 0.70`), and `records_to_dataframe` for training/serving schema parity.
- [train.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/train.py): Implemented `train_and_evaluate` and CLI entrypoint (`python -m ml_service.train`), performing stratified `train_test_split` prior to fitting and saving `model.joblib` plus `metrics.json` (`roc_auc`, `f1`, `precision`, `recall`).

### FastAPI Service & Schemas
- [schemas.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/schemas.py): Implemented Pydantic v2 models (`CustomerFeatures`, `BatchPredictionRequest`, `PredictionResponse`, `BatchPredictionResponse`, `HealthResponse`) using `ConfigDict(extra="forbid", str_strip_whitespace=True)`, numeric bounds with `allow_inf_nan=False`, and `Optional[Annotated[...]]` nullable fields (`total_charges`, `usage_score`, `region`).
- [app.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/src/ml_service/app.py): Implemented `create_app` and module-level `app` with `@asynccontextmanager` `lifespan` loading from `MODEL_PATH` / `METRICS_PATH` (or injected paths), `GET /health` (`200` healthy / `503` degraded), `POST /predict`, and `POST /predict/batch`.

### Containerization, Tests, CI & Documentation
- [Dockerfile](file:///c:/abinash_work/git/ml-fastapi-pipeline/Dockerfile) & [.dockerignore](file:///c:/abinash_work/git/ml-fastapi-pipeline/.dockerignore): Built a `python:3.11-slim` image that installs `requirements.txt`, pre-trains artifacts via `python -m ml_service.train --output-dir /app/artifacts`, switches to non-root `appuser` (`uid 1001`), includes a Python stdlib `HEALTHCHECK`, and launches `uvicorn`.
- [test_pipeline.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/tests/test_pipeline.py): Added offline tests for train/test leakage isolation, unseen categorical labels, `np.nan`/`None` missingness, risk-tier thresholds, and `train_and_evaluate` artifact + metrics persistence.
- [test_api.py](file:///c:/abinash_work/git/ml-fastapi-pipeline/tests/test_api.py): Added FastAPI `TestClient` tests for `200` responses (`/health`, `/predict`, `/predict/batch`, optional nulls + unseen category, env-var loading), `422` validation failures, and `503` behavior when the model artifact is absent.
- [ci.yml](file:///c:/abinash_work/git/ml-fastapi-pipeline/.github/workflows/ci.yml): Added GitHub Actions CI workflow on `ubuntu-latest` with Python `3.11`, pip caching keyed on `requirements.txt`, `timeout-minutes: 5`, `python -m py_compile src/ml_service/*.py tests/*.py`, and `python -m pytest -v`.
- [README.md](file:///c:/abinash_work/git/ml-fastapi-pipeline/README.md): Updated repository documentation with a Mermaid architecture flowchart, quickstart steps, `curl` examples, CI commands, and design notes.

## What Was Checked & Validation Status

### Completed Checks
- Verified all created files and byte sizes exist on disk under `c:\abinash_work\git\ml-fastapi-pipeline` via `Get-ChildItem`.
- Statically cross-checked feature names, dtypes, Pydantic v2 `Optional[Annotated[...]]` syntax, `ColumnTransformer` step names, `pyproject.toml` `pythonpath = ["src"]`, `Dockerfile` non-root permissions, and `.github/workflows/ci.yml` configuration.

### Not Executed Locally (Pending CI / Container Runtime)
> [!NOTE]
> Per your explicit constraint ("do NOT install Python on this Windows machine") and because Python, Docker, and Git are not installed locally, runtime execution (`py_compile`, `pytest`, `ml_service.train`, and `docker build`) could not be run on this host.

Run these commands in GitHub Actions (on push to `main`) or in a Python 3.11 / Docker environment to verify runtime execution:
```bash
python -m pip install -r requirements.txt
python -m py_compile src/ml_service/*.py tests/*.py
python -m pytest -v
```
