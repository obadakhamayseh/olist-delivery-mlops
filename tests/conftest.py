import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.config import load_config
from src.feature_schema import REQUIRED_RAW_FEATURES


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def project_config() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def test_df(project_root: Path) -> pd.DataFrame:
    parquet_path = project_root / "data" / "test.parquet"
    return pd.read_parquet(parquet_path)


@pytest.fixture(scope="session")
def raw_order(test_df: pd.DataFrame) -> dict:
    return test_df.iloc[0][REQUIRED_RAW_FEATURES].to_dict()


@pytest.fixture(scope="session")
def valid_order_payload(raw_order: dict) -> dict:
    payload = raw_order.copy()
    payload["order_purchase_timestamp"] = pd.to_datetime(
        payload["order_purchase_timestamp"]
    ).isoformat()
    payload["order_estimated_delivery_date"] = pd.to_datetime(
        payload["order_estimated_delivery_date"]
    ).isoformat()
    return payload


@pytest.fixture(scope="session")
def feature_list(project_root: Path, project_config: dict) -> dict:
    feature_path = project_root / project_config["paths"]["feature_list"]
    with open(feature_path, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def model_pipeline(project_root: Path, project_config: dict):
    pipeline_path = project_root / project_config["paths"]["pipeline"]
    return joblib.load(pipeline_path)


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)
