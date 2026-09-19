import pandas as pd
from fastapi.testclient import TestClient
from src.config import load_config
from app.main import app
from src.feature_schema import REQUIRED_RAW_FEATURES


client = TestClient(app)


def get_valid_order():
    df = pd.read_parquet("data/test.parquet")

    order = df.iloc[0][REQUIRED_RAW_FEATURES].to_dict()

    # Convert pandas Timestamps to JSON-compatible strings
    order["order_purchase_timestamp"] = (
        order["order_purchase_timestamp"].isoformat()
    )

    order["order_estimated_delivery_date"] = (
        order["order_estimated_delivery_date"].isoformat()
    )

    return order


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy"
    }


def test_model_info_endpoint():

    response = client.get("/model-info")

    assert response.status_code == 200

    body = response.json()

    assert body["model_name"] == "olist_delivery_model"
    config = load_config()
    assert body["model_version"] == config["model"]["version"]


def test_predict_endpoint():

    order = get_valid_order()

    response = client.post(
        "/predict",
        json=order,
    )

    assert response.status_code == 200

    body = response.json()

    assert body["prediction"] in [0, 1]
    assert 0.0 <= body["probability"] <= 1.0
    config = load_config()
    assert body["model_version"] == config["model"]["version"]
    assert body["latency_ms"] >= 0


def test_predict_rejects_extra_field():

    order = get_valid_order()

    order["is_late"] = 0

    response = client.post(
        "/predict",
        json=order,
    )

    assert response.status_code == 422


def test_batch_predict_endpoint():

    order_1 = get_valid_order()
    order_2 = get_valid_order()

    response = client.post(
        "/predict/batch",
        json=[order_1, order_2],
    )

    assert response.status_code == 200

    body = response.json()

    assert "predictions" in body
    assert len(body["predictions"]) == 2

    for result in body["predictions"]:
        assert result["prediction"] in [0, 1]
        assert 0.0 <= result["probability"] <= 1.0
        config = load_config()
        assert result["model_version"] == config["model"]["version"]
        assert result["latency_ms"] >= 0

def test_model_info_endpoint():
    response = client.get("/model-info")

    assert response.status_code == 200

    body = response.json()
    config = load_config()

    assert body["model_name"] == config["model"]["name"]
    assert body["model_version"] == config["model"]["version"]