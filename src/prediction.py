import time

import pandas as pd

from src.config import load_config
from src.feature_engineering import engineer_features
from src.logging_config import setup_logging
from src.model_loader import load_registered_model, load_feature_list
from src.validation import validate_order_input
from src.gx_validation import validate_dataframe


# Load production artifact once when the module starts
pipeline = load_registered_model()
feature_list = load_feature_list()

config = load_config()
logger = setup_logging()

MODEL_VERSION = config["model"]["version"]

INPUT_FEATURES = feature_list["all_input_features"]


def predict(order_data: dict) -> dict:
    """
    Make a prediction for one raw order.
    """

    start_time = time.perf_counter()

    # 1. Validate raw input
    validate_order_input(order_data)

    # 2. Convert raw input to DataFrame
    input_df = pd.DataFrame([order_data])

    # 3. Convert datetime columns to datetime
    input_df["order_purchase_timestamp"] = pd.to_datetime(
        input_df["order_purchase_timestamp"]
    )

    input_df["order_estimated_delivery_date"] = pd.to_datetime(
        input_df["order_estimated_delivery_date"]
    )

    # 4. Great Expectations validation
    if not validate_dataframe(input_df):
        raise ValueError("Input data failed Great Expectations validation.")

    # 5. Reproduce Task 2 feature engineering
    input_df = engineer_features(input_df)

    # 6. Check that all required features exist
    missing_features = [
        feature
        for feature in INPUT_FEATURES
        if feature not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features after feature engineering: "
            f"{missing_features}"
        )

    # 7. Select the exact 21 features in the correct order
    input_df = input_df[INPUT_FEATURES]

    # 8. Production pipeline handles:
    #    - preprocessing
    #    - encoding
    #    - scaling
    #    - model prediction
    prediction = pipeline.predict(input_df)[0]

    # 8. Get prediction probability
    probabilities = pipeline.predict_proba(input_df)[0]
    probability = probabilities[int(prediction)]

    # 9. Calculate latency
    latency_ms = (time.perf_counter() - start_time) * 1000

    # 10. Log prediction
    logger.info(
        "Prediction completed | input=%s | prediction=%s | "
        "probability=%.4f | latency_ms=%.2f | model_version=%s",
        order_data,
        int(prediction),
        float(probability),
        latency_ms,
        MODEL_VERSION,
    )

    # 11. Return prediction result
    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "model_version": MODEL_VERSION,
        "latency_ms": float(latency_ms),
    }