from src.config import load_config
import pandas as pd

from src.feature_schema import REQUIRED_RAW_FEATURES
from src.prediction import predict


def get_real_order():
    df = pd.read_parquet("data/test.parquet")

    # Use only the raw features allowed for inference
    return df.iloc[0][REQUIRED_RAW_FEATURES].to_dict()


def test_prediction_output():
    order = get_real_order()

    result = predict(order)

    # Output structure
    assert "prediction" in result
    assert "probability" in result
    assert "model_version" in result
    assert "latency_ms" in result

    # Prediction
    assert result["prediction"] in [0, 1]

    # Probability
    assert 0.0 <= result["probability"] <= 1.0

    # Model version
    config = load_config()
    assert result["model_version"] == config["model"]["version"]

    # Latency
    assert result["latency_ms"] >= 0