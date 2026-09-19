import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

from src.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_model():
    config = load_config()
    model_path = PROJECT_ROOT / config["paths"]["model"]
    return joblib.load(model_path)


def load_preprocessor():
    config = load_config()
    preprocessor_path = PROJECT_ROOT / config["paths"]["preprocessor"]
    return joblib.load(preprocessor_path)


def load_pipeline():
    config = load_config()
    pipeline_path = PROJECT_ROOT / config["paths"]["pipeline"]
    return joblib.load(pipeline_path)


def load_feature_list():
    config = load_config()
    feature_path = PROJECT_ROOT / config["paths"]["feature_list"]

    with open(feature_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_registered_model():
    config = load_config()

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        config["mlflow"]["tracking_uri"],
    )

    registered_model_name = config["mlflow"]["registered_model_name"]
    model_version = config["mlflow"]["model_version"]

    mlflow.set_tracking_uri(tracking_uri)

    model_uri = f"models:/{registered_model_name}/{model_version}"

    return mlflow.sklearn.load_model(model_uri)