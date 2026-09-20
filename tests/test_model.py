import pandas as pd
import pytest

from src.feature_engineering import engineer_features
from src.feature_schema import REQUIRED_RAW_FEATURES


@pytest.fixture(scope="module")
def model_input_data(test_df: pd.DataFrame, feature_list: dict) -> pd.DataFrame:
    X = test_df.iloc[:5][REQUIRED_RAW_FEATURES].copy()
    X["order_purchase_timestamp"] = pd.to_datetime(X["order_purchase_timestamp"])
    X["order_estimated_delivery_date"] = pd.to_datetime(
        X["order_estimated_delivery_date"]
    )
    X = engineer_features(X)
    return X[feature_list["all_input_features"]]


@pytest.mark.unit
def test_model_pipeline_loads(model_pipeline):
    assert model_pipeline is not None
    assert "preprocessor" in model_pipeline.named_steps
    assert "model" in model_pipeline.named_steps


@pytest.mark.unit
def test_model_prediction_shape(model_pipeline, model_input_data):
    predictions = model_pipeline.predict(model_input_data)
    assert len(predictions) == len(model_input_data)


@pytest.mark.unit
def test_model_probability_shape(model_pipeline, model_input_data):
    probabilities = model_pipeline.predict_proba(model_input_data)
    assert probabilities.shape[0] == len(model_input_data)
    assert probabilities.shape[1] == 2


@pytest.mark.unit
def test_model_prediction_values(model_pipeline, model_input_data):
    predictions = model_pipeline.predict(model_input_data)
    assert set(predictions).issubset({0, 1})


@pytest.mark.unit
def test_model_probability_range(model_pipeline, model_input_data):
    probabilities = model_pipeline.predict_proba(model_input_data)
    assert (probabilities >= 0.0).all()
    assert (probabilities <= 1.0).all()
