import pytest
from fastapi.testclient import TestClient

from src.config import load_config

config = load_config()


@pytest.mark.integration
def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


@pytest.mark.integration
def test_model_info_endpoint(client: TestClient):
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == config["model"]["name"]
    assert body["model_version"] == config["model"]["version"]


@pytest.mark.integration
def test_predict_endpoint(client: TestClient, valid_order_payload: dict):
    response = client.post("/predict", json=valid_order_payload)
    assert response.status_code == 200
    body = response.json()

    assert body["prediction"] in [0, 1]
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"] == config["model"]["version"]
    assert body["latency_ms"] >= 0


@pytest.mark.integration
def test_predict_rejects_extra_field(client: TestClient, valid_order_payload: dict):
    order = valid_order_payload.copy()
    order["is_late"] = 0
    response = client.post("/predict", json=order)
    assert response.status_code == 422


@pytest.mark.integration
def test_predict_missing_required_field(client: TestClient, valid_order_payload: dict):
    order = valid_order_payload.copy()
    order.pop("total_price")
    response = client.post("/predict", json=order)
    assert response.status_code == 422


@pytest.mark.integration
def test_predict_invalid_datetime(client: TestClient, valid_order_payload: dict):
    order = valid_order_payload.copy()
    order["order_purchase_timestamp"] = "not-a-datetime"
    response = client.post("/predict", json=order)
    assert response.status_code == 422


@pytest.mark.integration
def test_predict_invalid_data_gx_rejected(
    client: TestClient, valid_order_payload: dict
):
    order = valid_order_payload.copy()
    # item_count must be >= 1 according to Great Expectations schema
    order["item_count"] = 0.0
    response = client.post("/predict", json=order)
    assert response.status_code == 400
    assert "Great Expectations" in response.json()["detail"]


@pytest.mark.integration
def test_batch_predict_endpoint(client: TestClient, valid_order_payload: dict):
    order_1 = valid_order_payload.copy()
    order_2 = valid_order_payload.copy()

    response = client.post("/predict/batch", json=[order_1, order_2])
    assert response.status_code == 200

    body = response.json()
    assert "predictions" in body
    assert len(body["predictions"]) == 2

    for result in body["predictions"]:
        assert result["prediction"] in [0, 1]
        assert 0.0 <= result["probability"] <= 1.0
        assert result["model_version"] == config["model"]["version"]
        assert result["latency_ms"] >= 0


@pytest.mark.integration
def test_batch_predict_invalid_batch(client: TestClient, valid_order_payload: dict):
    invalid_order = valid_order_payload.copy()
    invalid_order.pop("total_price")

    response = client.post("/predict/batch", json=[invalid_order])
    assert response.status_code == 422


@pytest.mark.integration
def test_api_remains_healthy_after_failures(
    client: TestClient, valid_order_payload: dict
):
    bad_order = valid_order_payload.copy()
    bad_order["item_count"] = "invalid_type"
    client.post("/predict", json=bad_order)

    gx_bad_order = valid_order_payload.copy()
    gx_bad_order["item_count"] = -5.0
    client.post("/predict", json=gx_bad_order)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "healthy"}
