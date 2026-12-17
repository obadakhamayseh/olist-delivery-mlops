# Olist Delivery Prediction Service
### From Notebooks to Production — MLOps Task 3 Solution

A production-grade, end-to-end Machine Learning Engineering and Operations (MLOps) service for predicting late delivery orders in the Brazilian E-Commerce public dataset (Olist). This project transitions an exploratory machine learning pipeline from experimental Jupyter Notebooks (Task 2) into a resilient, scalable, containerized microservice architecture (Task 3).

---

## Table of Contents

1. [Project Overview & Business Problem](#1-project-overview--business-problem)
2. [End-to-End System Architecture](#2-end-to-end-system-architecture)
3. [Project Structure & Codebase Map](#3-project-structure--codebase-map)
4. [How the Project Was Built (Step-by-Step Evolution)](#4-how-the-project-was-built-step-by-step-evolution)
5. [Prerequisites & Environment Setup](#5-prerequisites--environment-setup)
6. [Running the Full System with Docker Compose](#6-running-the-full-system-with-docker-compose)
7. [Running Individual Scripts & Workflows](#7-running-individual-scripts--workflows)
8. [API Endpoints & Usage Guide](#8-api-endpoints--usage-guide)
9. [Runtime Monitoring, JSONL Logging & Drift Detection](#9-runtime-monitoring-jsonl-logging--drift-detection)
10. [Automated Test Suite & Pytest Markers](#10-automated-test-suite--pytest-markers)
11. [Code Quality, Linting & Pre-Commit Hooks](#11-code-quality-linting--pre-commit-hooks)
12. [CI/CD Pipeline Architecture](#12-cicd-pipeline-architecture)

---

## 1. Project Overview & Business Problem

In e-commerce operations, delivery punctuality is a primary driver of customer satisfaction, review scores, and repeat purchases.

- **Mathematical Objective**: Binary Classification to predict whether a placed customer order will arrive after the estimated delivery date (`is_late = 1`) or on time (`is_late = 0`).
- **MLOps Engineering Objective**: Transition the trained Random Forest model and preprocessing logic from Task 2 into a robust production ecosystem that provides:
  - High-throughput, low-latency REST API for single and batch predictions.
  - Strict schema enforcement and runtime data quality gates before inference to prevent silent data corruption.
  - Centralized model lifecycle management and artifact versioning via MLflow Model Registry and DVC.
  - Runtime service observability, structured JSON Lines (JSONL) prediction logging for future ground-truth evaluation, and distribution drift alerting.
  - Comprehensive automated testing and continuous integration (CI/CD).

---

## 2. End-to-End System Architecture

The service is architected around isolated, interacting Docker container microservices:

```text
[Client / Frontend / External System]
                  │
                  ▼ HTTP Requests (JSON)
       ┌───────────────────────────────────────────┐
       │             FastAPI Service               │
       │              (Port: 8000)                 │
       │  - Pydantic Schema Validation             │
       │  - Great Expectations Data Gate           │
       │  - Task 2 Feature Engineering Pipeline    │
       │  - Runtime Metrics Tracker & JSONL Logger │
       └───────┬───────────────────────────┬───────┘
               │                           │
       Loads Model at Startup        Persists Logs
               │                           │
               ▼                           ▼
    ┌──────────────────────┐    ┌─────────────────────────┐
    │ MLflow Model Registry│    │ logs/predictions.jsonl  │
    │    (Port: 5000)      │    │ logs/app.log            │
    └────┬────────────┬────┘    └─────────────────────────┘
         │            │
         ▼            ▼
   ┌───────────┐ ┌────────────────┐
   │PostgreSQL │ │  RustFS (S3)   │
   │  Backend  │ │ Artifact Store │
   │ (Port 5432)│ │  (Port 9000)   │
   └───────────┘ └────────────────┘
```

### Core Architecture Components:
1. **FastAPI Web Service**: High-performance asynchronous REST API serving inference and monitoring endpoints with automatic interactive OpenAPI documentation (Swagger UI).
2. **MLflow Model Registry**: Centralized model registry and tracking server; the API dynamically loads the production-ready pipeline (`olist_delivery_model:2`) from the registry upon startup rather than coupling directly to local files.
3. **PostgreSQL**: Production relational database providing transactional backend storage for MLflow runs, parameters, metrics, and model version metadata.
4. **RustFS (S3-Compatible Object Store)**: High-performance S3 storage engine hosting serialized model artifacts, transformers, and signatures.
5. **Great Expectations (GX)**: Strict runtime data contract validation gate ensuring data types, non-null guarantees, and domain value constraints prior to model scoring.
6. **Runtime Monitoring & Logging**: Thread-safe in-memory metrics tracker calculating throughput, latencies, class distributions, and empirical drift heuristics, accompanied by structured JSONL persistence.
7. **DVC (Data Version Control)**: Git-friendly tracking and caching of large dataset artifacts (`data/test.parquet.dvc`).

---

## 3. Project Structure & Codebase Map

```text
Task3_Solution/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Production multi-stage GitHub Actions CI/CD pipeline
├── app/
│   ├── __init__.py
│   └── main.py                    # FastAPI application, Pydantic schemas, endpoints & error handlers
├── config/
│   └── config.yaml                # Centralized project configuration, paths, model versions & alert thresholds
├── data/
│   ├── test.parquet               # Sample evaluation dataset from Task 2 split
│   └── test.parquet.dvc           # DVC pointer and hash tracking the dataset
├── gx/
│   ├── great_expectations.yml     # Great Expectations store and datasource configuration
│   └── expectations/
│       └── olist_input_schema.json# Serialized Great Expectations validation suite
├── models/
│   ├── feature_list.json          # Ordered list of exact features expected by the trained model
│   ├── final_model.joblib         # Raw Random Forest classifier artifact from Task 2
│   ├── preprocessor.joblib        # Fitted ColumnTransformer (encoding + scaling) from Task 2
│   └── model_pipeline.joblib      # Unified scikit-learn Pipeline combining preprocessor + classifier
├── requirements/
│   ├── runtime.txt                # Lean runtime dependencies for production container
│   ├── dev.txt                    # Development, testing, linting, and pre-commit dependencies
│   └── mlflow.txt                 # MLflow integration dependencies
├── src/
│   ├── __init__.py
│   ├── config.py                  # Dynamic project root resolver and YAML configuration loader
│   ├── feature_engineering.py     # Deterministic feature derivation logic matching Task 2
│   ├── feature_schema.py          # Mandatory raw input feature definitions
│   ├── gx_validation.py           # Great Expectations validation runner and schema checker
│   ├── logging_config.py          # Unified application logging setup (Console + File)
│   ├── model_loader.py            # Model loading utilities (Local Joblib + MLflow Model Registry)
│   ├── monitoring.py              # In-memory metrics tracker, drift calculator, and JSONL logger
│   ├── prediction.py              # End-to-end inference pipeline execution logic
│   ├── register_model.py          # Automation script to register model pipeline into MLflow Registry
│   └── validation.py              # Fast preliminary input validation (dictionary format and ISO datetimes)
├── tests/
│   ├── conftest.py                # Pytest session-scoped fixtures (cached dataframes, pipeline, client)
│   ├── test_api.py                # Integration tests for FastAPI endpoints and error handling
│   ├── test_data.py               # Data integrity, schema presence, and target checks
│   ├── test_great_expectations.py # Data quality constraint and schema violation tests
│   ├── test_mlflow_registry.py    # MLflow server connectivity and model registry validation
│   ├── test_model.py              # Scikit-learn pipeline inference, shapes, and value range tests
│   ├── test_monitoring.py         # MetricsTracker, drift detection, and alert evaluation tests
│   ├── test_prediction.py         # End-to-end predict() execution verification
│   └── test_validation.py         # Preliminary input schema validation tests
├── .pre-commit-config.yaml        # Pre-commit hook definitions (formatting, linting, hygiene)
├── compare_task3.py               # Script verifying 100% numerical parity between Task 2 and Task 3
├── docker-compose.yml             # Full microservice stack (Postgres + RustFS + MLflow + FastAPI)
├── docker-compose.api-only.yml    # Standalone API container composition
├── Dockerfile                     # Production multi-layer Dockerfile for FastAPI
├── pyproject.toml                 # Ruff and Black tool configuration (Python 3.13)
├── pytest.ini                     # Pytest configuration, registered markers, and warning filters
└── README.md                      # Comprehensive project documentation
```

---

## 4. How the Project Was Built (Step-by-Step Evolution)

### Step 1: Pipeline Unification & Serialization (Task 2 -> Task 3)
- In Task 2, the feature preprocessor (`ColumnTransformer`) and classification model (`RandomForestClassifier`) were stored as separate binary artifacts.
- We constructed a single, unified `sklearn.pipeline.Pipeline` combining preprocessing and classification into `model_pipeline.joblib`. This artifact was fitted and serialized under `scikit-learn 1.7.2`, ensuring identical numerical behavior while eliminating manual multi-step transformation code during inference.

### Step 2: Production MLflow Registry Deployment
- Docker Compose was configured with PostgreSQL as the metadata store and RustFS (S3) as the binary artifact repository.
- `src/register_model.py` was developed to load `model_pipeline.joblib`, automatically infer the MLflow model signature (`infer_signature`) with input and output schemas, record validation metrics, and register the artifact under the registered model name `olist_delivery_model` with version `2`.

### Step 3: API Design & Multi-Layer Defensive Validation
- FastAPI was selected for asynchronous throughput, typed schema validation via Pydantic, and native OpenAPI generation.
- **Layer 1 (Pydantic)**: Strict field typing, automatic datetime parsing, and `extra="forbid"` configuration rejecting unauthorized parameters with HTTP 422.
- **Layer 2 (Great Expectations)**: Domain constraint verification in `src/gx_validation.py` verifying non-null constraints, numerical types (`float64`/`int64`), and boundary checks (`item_count >= 1`, `total_price >= 0`) returning HTTP 400 upon violation.

### Step 4: Test Suite Modularization & Performance Optimization
- Refactored the test suite into modular markers (`unit`, `data`, `integration`, `mlflow`, `slow`).
- Introduced centralized, session-scoped fixtures in `tests/conftest.py` (`test_df`, `model_pipeline`, `feature_list`) to prevent redundant disk I/O.
- Optimized Great Expectations evaluation to suppress internal interactive metric recalculation warnings.
- **Result**: Test suite grew from 21 to **43 comprehensive tests**, while execution duration dropped from 18 seconds to **6.8 seconds** with **zero warnings**.

### Step 5: Code Quality & Pre-Commit Integration
- Configured Ruff (linter/import sorter) and Black (formatter) in `pyproject.toml` targeting Python 3.13.
- Integrated git hooks in `.pre-commit-config.yaml` to enforce trailing whitespace removal, end-of-file newlines, valid YAML, Ruff linting, and Black formatting.

### Step 6: Multi-Stage CI/CD Pipeline
- Authored `.github/workflows/ci.yml` running on every push and pull request.
- Independent stages: `quality` (Ruff/Black) -> `tests` (isolated unit/data tests in < 0.5s without external dependencies) -> `integration` (starts Docker Compose, tests API and MLflow, and cleanly tears down) -> `docker` (verifies production container build).

### Step 7: Runtime Monitoring, Logging & Drift Observability
- Implemented `src/monitoring.py` tracking request outcomes, latencies, and prediction distributions.
- Established an empirical baseline class 1 ratio (`6.6%`) from Task 2 test data to compute distribution drift scores.
- Implemented structured JSONL persistence (`logs/predictions.jsonl`) retaining essential join keys (`customer_zip_code_prefix`, timestamps) while omitting sensitive customer PII.
- Exposed all operational metrics through `GET /metrics`.

---

## 5. Prerequisites & Environment Setup

### Prerequisites:
- **Operating System**: Windows 10/11, macOS, or Linux.
- **Python**: Version 3.13.x.
- **Docker & Docker Compose**: Installed and running.
- **Git**: Installed.

### Local Environment Setup:

```bash
# 1. Clone or navigate to your local repository directory
cd <path-to-project>/Task3_Solution   # Replace <path-to-project> with your local directory path

# 2. Create a Python 3.13 virtual environment
python -m venv .venv

# 3. Activate the virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 4. Upgrade pip and install all development and runtime dependencies
python -m pip install --upgrade pip
pip install -r requirements/dev.txt
```

---

## 6. Running the Full System with Docker Compose

To spin up the complete microservice ecosystem (PostgreSQL + RustFS S3 + MLflow + FastAPI):

```bash
# Build the Docker images
docker compose build

# Launch all microservices in the background
docker compose up -d

# Verify that all 4 containers are healthy and running
docker compose ps
```

### Exposed Microservice Interfaces:
- **FastAPI Application**: `http://localhost:8000`
- **Interactive API Documentation (Swagger UI)**: `http://localhost:8000/docs`
- **MLflow Tracking & Registry UI**: `http://localhost:5000`
- **RustFS Object Store Console**: `http://localhost:9001` (Username: `rustfsadmin`, Password: `rustfssecret`)

### Stopping the Services:
```bash
# Stop containers while preserving volume data
docker compose down

# Stop containers and remove volumes (clean reset)
docker compose down -v
```

---

## 7. Running Individual Scripts & Workflows

### A. Model Registration in MLflow:
To register or update the production pipeline in the MLflow Model Registry:
```bash
python src/register_model.py
```

### B. Task 2 vs. Task 3 Numerical Parity Verification:
The `compare_task3.py` script loads the original Task 2 model and preprocessor, runs feature engineering on a test order, sends the exact same order to the Task 3 FastAPI endpoint, and compares the resulting probabilities:
```bash
python compare_task3.py
```
**Expected Output**:
```text
============================================================
TASK 2 vs TASK 3 COMPARISON
============================================================
Order ID: b3b54427f53d13f6063ef7007bf7d371

Task 2:
  Prediction : 0
  Probability: 0.5500498898

Task 3 API:
  Prediction : 0
  Probability: 0.5500498898

Difference:
  Probability difference: 0.0000000000

Result:
  Prediction MATCH
  Probability MATCH
============================================================
```

### C. Running FastAPI Locally for Development:
To run the inference server directly on your host machine without Docker:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## 8. API Endpoints & Usage Guide

### 1. Service Health: `GET /health`
Verifies that the inference service is online and ready to accept traffic.
```bash
curl -s http://localhost:8000/health
```
**Response (200 OK)**:
```json
{
  "status": "healthy"
}
```

### 2. Model Information: `GET /model-info`
Returns active model name and version loaded from configuration.
```bash
curl -s http://localhost:8000/model-info
```
**Response (200 OK)**:
```json
{
  "model_name": "olist_delivery_model",
  "model_version": "2"
}
```

### 3. Single Order Prediction: `POST /predict`
Predicts late delivery probability for one raw customer order.
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "item_count": 1.0,
    "total_price": 29.99,
    "avg_price": 29.99,
    "total_freight": 8.72,
    "unique_product_count": 1.0,
    "unique_seller_count": 1.0,
    "payment_count": 1.0,
    "total_payment_value": 38.71,
    "max_payment_installments": 1.0,
    "customer_zip_code_prefix": 4087,
    "customer_state": "SP",
    "primary_payment_type": "credit_card",
    "customer_city": "sao paulo",
    "order_purchase_timestamp": "2018-06-21T08:41:07",
    "order_estimated_delivery_date": "2018-07-04T00:00:00"
  }'
```
**Response (200 OK)**:
```json
{
  "prediction": 0,
  "probability": 0.5500498898244972,
  "model_version": "2",
  "latency_ms": 42.15
}
```

### 4. Batch Order Prediction: `POST /predict/batch`
Accepts a JSON array of orders and returns predictions for each item.
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '[
    {
      "item_count": 1.0,
      "total_price": 29.99,
      "avg_price": 29.99,
      "total_freight": 8.72,
      "unique_product_count": 1.0,
      "unique_seller_count": 1.0,
      "payment_count": 1.0,
      "total_payment_value": 38.71,
      "max_payment_installments": 1.0,
      "customer_zip_code_prefix": 4087,
      "customer_state": "SP",
      "primary_payment_type": "credit_card",
      "customer_city": "sao paulo",
      "order_purchase_timestamp": "2018-06-21T08:41:07",
      "order_estimated_delivery_date": "2018-07-04T00:00:00"
    }
  ]'
```

### 5. Runtime Metrics: `GET /metrics`
Returns real-time service metrics, latency figures, prediction distributions, drift status, and alert flags.
```bash
curl -s http://localhost:8000/metrics
```

---

## 9. Runtime Monitoring, JSONL Logging & Drift Detection

The application features a built-in monitoring module (`src/monitoring.py`) engineered for operational visibility without external dependencies:

### Exposed Metrics Structure:
```json
{
  "requests": {
    "total": 100,
    "successful": 96,
    "errors": 4,
    "error_rate": 0.04,
    "validation_errors": 4,
    "prediction_errors": 0
  },
  "latency": {
    "last_ms": 42.1,
    "average_ms": 48.5,
    "max_ms": 112.3
  },
  "predictions": {
    "total": 96,
    "class_0": 90,
    "class_1": 6,
    "class_0_ratio": 0.9375,
    "class_1_ratio": 0.0625,
    "average_probability": 0.8123,
    "distribution_by_hour": {
      "2026-09-20-02": {"class_0": 90, "class_1": 6}
    }
  },
  "drift": {
    "status": "normal",
    "score": 0.0035,
    "threshold": 0.15,
    "reference_class_1_ratio": 0.066,
    "current_class_1_ratio": 0.0625
  },
  "alerts": {
    "high_latency": false,
    "high_error_rate": false,
    "prediction_distribution_drift": false
  },
  "model_version": "2"
}
```

### Structured Prediction Logging (`logs/predictions.jsonl`):
Every successful prediction appends one structured JSON Lines record:
```json
{"timestamp": "2026-09-20T02:45:00.123456+00:00", "model_version": "2", "prediction": 0, "probability": 0.55, "latency_ms": 42.15, "customer_zip_code_prefix": 4087, "order_purchase_timestamp": "2018-06-21T08:41:07", "order_estimated_delivery_date": "2018-07-04T00:00:00"}
```
- **Auditing & Ground-Truth Joining**: Contains zero customer PII while preserving order timestamps and zip code prefix to enable future joining against actual delivery dates for offline confusion matrix evaluation.

#### Inspecting Prediction Logs:
```bash
# View the 10 most recent predictions
tail -n 10 logs/predictions.jsonl

# Count total predictions recorded
wc -l logs/predictions.jsonl
```

### Empirical Drift Detection & Alert Rules:
- **Baseline Reference**: Derived from the Task 2 historical test set where late orders represent `6.6%` (`class_1_ratio = 0.066`).
- **Drift Score**:
  $$\text{score} = |\text{current\_class\_1\_ratio} - 0.066|$$
- **Alert Flags**:
  - `high_latency`: Triggered when `average_ms > 500.0`.
  - `high_error_rate`: Triggered when `error_rate > 0.05` (with $\ge 5$ requests).
  - `prediction_distribution_drift`: Triggered when $\text{score} > 0.15$ (with $\ge 10$ predictions).

---

## 10. Automated Test Suite & Pytest Markers

The repository includes **43 automated tests** organized across markers:

| Marker | Description | Typical Execution Time |
| :--- | :--- | :--- |
| `unit` | Fast, isolated logic, schema, model, and monitoring tests (no external services) | **~0.44s** |
| `data` | Dataset existence, raw feature schema, target binary constraints | **~0.15s** |
| `integration` | API route status codes, Great Expectations gates, and MLflow registry | **~6.8s** |
| `mlflow` | Tests requiring active MLflow tracking server and model registry | **~4.0s** |

### Test Execution Commands:

```bash
# Run the complete test suite (all 43 tests)
python -m pytest -q

# Run fast isolated unit tests only
python -m pytest -m unit -q

# Run integration tests only
python -m pytest -m integration -q

# Run MLflow registry integration tests only
python -m pytest -m mlflow -q

# Run tests and generate a JUnit XML report for CI/CD
python -m pytest --junitxml=test-results.xml -q
```

---

## 11. Code Quality, Linting & Pre-Commit Hooks

We utilize **Ruff** for high-speed linting/import sorting and **Black** for deterministic code formatting.

### Quality Commands:

```bash
# Run Ruff linting checks
ruff check .

# Run Black formatting verification
black --check .

# Automatically reformat code and fix auto-fixable lint issues
black .
ruff check --fix .

# Run all pre-commit hooks on every file
pre-commit run --all-files
```

### Pre-Commit Hooks Configured (`.pre-commit-config.yaml`):
- `trailing-whitespace`: Trims trailing whitespace.
- `end-of-file-fixer`: Enforces a trailing newline at end of files.
- `check-yaml`: Validates YAML syntax across configurations.
- `ruff`: Executes linting checks.
- `black`: Enforces standard formatting.

---

## 12. CI/CD Pipeline Architecture

The continuous integration workflow (`.github/workflows/ci.yml`) executes automatically on every `push` and `pull_request` targeting `main` and `master`:

```text
quality (Ruff check & Black check)
  │
  ▼
tests (Unit, Data, Model Tests — Fast, runs in < 1s without Docker)
  ├──► integration (Starts Postgres + RustFS + MLflow via Compose -> Runs API & MLflow tests -> Teardown)
  └──► docker (Builds production container image: olist-api:test)
```

- **Efficiency**: Fast tests provide immediate feedback without waiting for container boot times.
- **Reliability**: Integration tests validate real multi-container networking before code merge.
- **Fail-Safe**: The pipeline strictly halts if linting, formatting, tests, or Docker building fail.
