import pandas as pd

from src.feature_engineering import engineer_features
from src.feature_schema import REQUIRED_RAW_FEATURES
from src.model_loader import load_feature_list, load_pipeline


def get_test_data():

    df = pd.read_parquet("data/test.parquet")

    # Start from the same raw input used by the API
    X = df.iloc[:5][REQUIRED_RAW_FEATURES].copy()

    # Convert datetime columns
    X["order_purchase_timestamp"] = pd.to_datetime(
        X["order_purchase_timestamp"]
    )

    X["order_estimated_delivery_date"] = pd.to_datetime(
        X["order_estimated_delivery_date"]
    )

    # Reproduce production feature engineering
    X = engineer_features(X)

    # Load the exact feature order expected by the model
    feature_list = load_feature_list()

    X = X[feature_list["all_input_features"]]

    return X


def test_model_pipeline_loads():

    pipeline = load_pipeline()

    assert pipeline is not None
    assert "preprocessor" in pipeline.named_steps
    assert "model" in pipeline.named_steps


def test_model_prediction_shape():

    pipeline = load_pipeline()
    X = get_test_data()

    predictions = pipeline.predict(X)

    assert len(predictions) == len(X)


def test_model_probability_shape():

    pipeline = load_pipeline()
    X = get_test_data()

    probabilities = pipeline.predict_proba(X)

    assert probabilities.shape[0] == len(X)
    assert probabilities.shape[1] == 2


def test_model_prediction_values():

    pipeline = load_pipeline()
    X = get_test_data()

    predictions = pipeline.predict(X)

    assert set(predictions).issubset({0, 1})