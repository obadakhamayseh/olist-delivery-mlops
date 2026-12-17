# Olist Delivery Prediction — End-to-End MLOps Platform

An end-to-end Machine Learning Engineering & MLOps monorepo for predicting late customer deliveries on the **Brazilian E-Commerce Public Dataset by Olist**. This repository unifies the complete ML lifecycle—from relational database ingestion and exploratory modeling to a containerized, CI/CD-verified production inference microservice.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Stage 1: Data Ingestion<br/>PostgreSQL + Docker + SQL"] --> B["Stage 2: Model Training<br/>EDA, Feature Engineering & Tuning"]
    B --> C["Stage 3: Prediction Service<br/>FastAPI + MLflow + DVC + GX + Docker"]
    C --> D["CI/CD Pipeline<br/>Ruff, Black, Pytest & Docker Build"]
```

---

## Repository Structure

| Stage | Directory | Description | Key Technologies |
|---|---|---|---|
| **Stage 1** | [`01-data-ingestion/`](./01-data-ingestion/) | Relational schema across 9 Olist entities, Dockerized PostgreSQL ingestion, and SQL integrity verification | PostgreSQL, Docker Compose, SQL |
| **Stage 2** | [`02-model-training/`](./02-model-training/) | 6-notebook reproducible ML pipeline: joining tables, label creation, temporal splitting, EDA, feature engineering, model tuning & evaluation | Python, Jupyter, scikit-learn, Parquet, Git LFS |
| **Stage 3** | [`03-prediction-service/`](./03-prediction-service/) | Production inference microservice with data validation, model registry, versioned pipelines, automated tests, and container deployment | FastAPI, MLflow, DVC, Great Expectations, Docker, GitHub Actions |

---

## Quick Start

Each stage is self-contained and includes its own detailed documentation:

1. **Data Foundation:** See [`01-data-ingestion/README.md`](./01-data-ingestion/README.md) to spin up PostgreSQL and load the 9 relational Olist tables.
2. **Experimentation & Training:** See [`02-model-training/README.md`](./02-model-training/README.md) to walk through the 6 notebooks (`01_read_and_join.ipynb` → `06_train_tune_evaluate.ipynb`) and generated artifacts.
3. **Production Service:** See [`03-prediction-service/README.md`](./03-prediction-service/README.md) to run the FastAPI + MLflow stack via Docker Compose and execute unit, data, and integration tests.

---

## Quality & Automation

- **Code Quality:** Ruff & Black formatting checks via pre-commit and GitHub Actions.
- **Data & Pipeline Validation:** Great Expectations (`gx/`) and DVC pipeline tracking.
- **Testing:** Automated `pytest` suites covering unit, data, model, integration, and MLflow registration tests.
- **Containerization:** Multi-service Docker Compose setup and production `Dockerfile`.
