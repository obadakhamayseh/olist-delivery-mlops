import json

import pytest
from fastapi.testclient import TestClient

from src.config import PROJECT_ROOT, load_config
from src.monitoring import MetricsTracker, metrics_tracker


@pytest.fixture(autouse=True)
def clean_tracker():
    """Reset the global metrics tracker before and after each test."""
    metrics_tracker.reset()
    yield
    metrics_tracker.reset()


@pytest.fixture
def local_tracker():
    """Create an isolated MetricsTracker instance for unit tests."""
    return MetricsTracker()


@pytest.mark.unit
def test_initial_metrics_are_correct(local_tracker: MetricsTracker):
    metrics = local_tracker.get_metrics()

    assert metrics["requests"]["total"] == 0
    assert metrics["requests"]["successful"] == 0
    assert metrics["requests"]["errors"] == 0
    assert metrics["requests"]["error_rate"] == 0.0

    assert metrics["latency"]["average_ms"] == 0.0
    assert metrics["latency"]["max_ms"] == 0.0

    assert metrics["predictions"]["total"] == 0
    assert metrics["predictions"]["class_0"] == 0
    assert metrics["predictions"]["class_1"] == 0
    assert metrics["predictions"]["class_0_ratio"] == 0.0
    assert metrics["predictions"]["class_1_ratio"] == 0.0

    assert metrics["drift"]["status"] == "normal"
    assert metrics["drift"]["score"] == 0.0

    assert metrics["alerts"]["high_latency"] is False
    assert metrics["alerts"]["high_error_rate"] is False
    assert metrics["alerts"]["prediction_distribution_drift"] is False


@pytest.mark.unit
def test_successful_request_increments_request_count(local_tracker: MetricsTracker):
    local_tracker.record_request(success=True, latency_ms=45.0)
    metrics = local_tracker.get_metrics()

    assert metrics["requests"]["total"] == 1
    assert metrics["requests"]["successful"] == 1
    assert metrics["requests"]["errors"] == 0
    assert metrics["requests"]["error_rate"] == 0.0


@pytest.mark.unit
def test_failed_request_increments_error_count(local_tracker: MetricsTracker):
    local_tracker.record_request(
        success=False, latency_ms=10.0, error_type="validation"
    )
    metrics = local_tracker.get_metrics()

    assert metrics["requests"]["total"] == 1
    assert metrics["requests"]["successful"] == 0
    assert metrics["requests"]["errors"] == 1
    assert metrics["requests"]["validation_errors"] == 1
    assert metrics["requests"]["error_rate"] == 1.0


@pytest.mark.unit
def test_latency_is_recorded(local_tracker: MetricsTracker):
    local_tracker.record_request(success=True, latency_ms=50.0)
    local_tracker.record_request(success=True, latency_ms=150.0)
    metrics = local_tracker.get_metrics()

    assert metrics["latency"]["last_ms"] == 150.0
    assert metrics["latency"]["average_ms"] == 100.0
    assert metrics["latency"]["max_ms"] == 150.0


@pytest.mark.unit
def test_prediction_classes_are_counted(local_tracker: MetricsTracker):
    local_tracker.record_prediction(prediction=0, probability=0.85, latency_ms=40.0)
    local_tracker.record_prediction(prediction=1, probability=0.72, latency_ms=45.0)
    metrics = local_tracker.get_metrics()

    assert metrics["predictions"]["total"] == 2
    assert metrics["predictions"]["class_0"] == 1
    assert metrics["predictions"]["class_1"] == 1


@pytest.mark.unit
def test_prediction_distribution_ratios_are_correct(local_tracker: MetricsTracker):
    for _ in range(3):
        local_tracker.record_prediction(prediction=0, probability=0.9, latency_ms=30.0)
    local_tracker.record_prediction(prediction=1, probability=0.8, latency_ms=35.0)

    metrics = local_tracker.get_metrics()
    assert metrics["predictions"]["total"] == 4
    assert metrics["predictions"]["class_0_ratio"] == 0.75
    assert metrics["predictions"]["class_1_ratio"] == 0.25


@pytest.mark.unit
def test_error_rate_calculation(local_tracker: MetricsTracker):
    for _ in range(8):
        local_tracker.record_request(success=True, latency_ms=20.0)
    for _ in range(2):
        local_tracker.record_request(
            success=False, latency_ms=10.0, error_type="validation"
        )

    metrics = local_tracker.get_metrics()
    assert metrics["requests"]["total"] == 10
    assert metrics["requests"]["successful"] == 8
    assert metrics["requests"]["errors"] == 2
    assert metrics["requests"]["error_rate"] == 0.20


@pytest.mark.unit
def test_drift_signal_normal_distribution(local_tracker: MetricsTracker):
    # Baseline class_1 ratio is ~0.066. Record 19 class 0 and 1 class 1 (ratio = 0.05)
    for _ in range(19):
        local_tracker.record_prediction(prediction=0, probability=0.9, latency_ms=25.0)
    local_tracker.record_prediction(prediction=1, probability=0.6, latency_ms=25.0)

    metrics = local_tracker.get_metrics()
    assert metrics["predictions"]["total"] == 20
    assert metrics["drift"]["status"] == "normal"
    assert metrics["alerts"]["prediction_distribution_drift"] is False


@pytest.mark.unit
def test_drift_warning_triggered_when_threshold_exceeded(local_tracker: MetricsTracker):
    # Reference class_1 is ~0.066, threshold is 0.15.
    # Record 10 predictions with class_1 = 5 (ratio = 0.50, diff = ~0.434 > 0.15)
    for _ in range(5):
        local_tracker.record_prediction(prediction=0, probability=0.9, latency_ms=20.0)
    for _ in range(5):
        local_tracker.record_prediction(prediction=1, probability=0.7, latency_ms=20.0)

    metrics = local_tracker.get_metrics()
    assert metrics["predictions"]["total"] == 10
    assert metrics["drift"]["status"] == "warning"
    assert metrics["drift"]["score"] > 0.15
    assert metrics["alerts"]["prediction_distribution_drift"] is True


@pytest.mark.unit
def test_alert_conditions(local_tracker: MetricsTracker):
    # 1. High latency alert (threshold = 500 ms)
    local_tracker.record_request(success=True, latency_ms=650.0)
    metrics = local_tracker.get_metrics()
    assert metrics["alerts"]["high_latency"] is True

    # 2. High error rate alert (requires >= 5 requests and error_rate > 0.05)
    local_tracker.reset()
    for _ in range(4):
        local_tracker.record_request(success=True, latency_ms=50.0)
    for _ in range(2):
        local_tracker.record_request(
            success=False, latency_ms=50.0, error_type="server_error"
        )

    metrics = local_tracker.get_metrics()
    # total=6, errors=2, error_rate=0.3333 > 0.05
    assert metrics["alerts"]["high_error_rate"] is True


@pytest.mark.unit
def test_prediction_log_is_created_and_structured(local_tracker: MetricsTracker):
    config = load_config()
    log_rel = config.get("monitoring", {}).get(
        "prediction_log_file", "logs/predictions.jsonl"
    )
    log_path = PROJECT_ROOT / log_rel

    # Record sample prediction
    sample_order = {
        "customer_zip_code_prefix": 14050,
        "order_purchase_timestamp": "2018-05-01T12:00:00",
        "order_estimated_delivery_date": "2018-05-15T12:00:00",
    }
    local_tracker.record_prediction(
        prediction=1,
        probability=0.8123,
        latency_ms=42.5,
        order_data=sample_order,
    )

    assert log_path.exists(), f"Log file was not created: {log_path}"

    with open(log_path, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) > 0
    last_record = json.loads(lines[-1])

    assert "timestamp" in last_record
    assert last_record["model_version"] == config["model"]["version"]
    assert last_record["prediction"] == 1
    assert last_record["probability"] == 0.8123
    assert last_record["latency_ms"] == 42.5
    assert last_record["customer_zip_code_prefix"] == 14050


@pytest.mark.integration
def test_metrics_endpoint_api(client: TestClient, valid_order_payload: dict):
    # Send a valid prediction
    res_predict = client.post("/predict", json=valid_order_payload)
    assert res_predict.status_code == 200

    # Query metrics endpoint
    res_metrics = client.get("/metrics")
    assert res_metrics.status_code == 200
    data = res_metrics.json()

    # Validate top-level structure
    assert "requests" in data
    assert "latency" in data
    assert "predictions" in data
    assert "drift" in data
    assert "alerts" in data
    assert "model_version" in data

    assert data["requests"]["total"] >= 1
    assert data["requests"]["successful"] >= 1
    assert data["predictions"]["total"] >= 1
    assert data["latency"]["average_ms"] > 0.0
