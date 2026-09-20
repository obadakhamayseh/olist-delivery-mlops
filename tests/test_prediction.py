import pytest

from src.config import load_config
from src.prediction import predict

config = load_config()


@pytest.mark.integration
def test_prediction_output(raw_order: dict):
    result = predict(raw_order.copy())

    assert "prediction" in result
    assert "probability" in result
    assert "model_version" in result
    assert "latency_ms" in result

    assert result["prediction"] in [0, 1]
    assert 0.0 <= result["probability"] <= 1.0
    assert result["model_version"] == config["model"]["version"]
    assert result["latency_ms"] >= 0
