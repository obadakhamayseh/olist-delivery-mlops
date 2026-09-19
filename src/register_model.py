from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature

from src.feature_engineering import engineer_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "model_pipeline.joblib"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "test.parquet"
FEATURE_LIST_PATH = PROJECT_ROOT / "models" / "feature_list.json"

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "olist_delivery_prediction"
REGISTERED_MODEL_NAME = "olist_delivery_model"


def main():
    # ---------------------------------------------------------
    # 1. Check required files
    # ---------------------------------------------------------
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model pipeline not found: {MODEL_PATH}"
        )

    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Test data not found: {TEST_DATA_PATH}"
        )

    if not FEATURE_LIST_PATH.exists():
        raise FileNotFoundError(
            f"Feature list not found: {FEATURE_LIST_PATH}"
        )

    # ---------------------------------------------------------
    # 2. Connect to MLflow
    # ---------------------------------------------------------
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        mlflow.create_experiment(EXPERIMENT_NAME)

    mlflow.set_experiment(EXPERIMENT_NAME)

    # ---------------------------------------------------------
    # 3. Load the already-trained production pipeline
    # ---------------------------------------------------------
    pipeline = joblib.load(MODEL_PATH)

    # ---------------------------------------------------------
    # 4. Load test data
    # ---------------------------------------------------------
    df = pd.read_parquet(TEST_DATA_PATH)

    # Convert datetime columns
    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"]
    )

    df["order_estimated_delivery_date"] = pd.to_datetime(
        df["order_estimated_delivery_date"]
    )

    # ---------------------------------------------------------
    # 5. Reproduce the same feature engineering
    # ---------------------------------------------------------
    df = engineer_features(df)

    # ---------------------------------------------------------
    # 6. Select exactly the features expected by the pipeline
    # ---------------------------------------------------------

    import json

    with open(FEATURE_LIST_PATH, "r", encoding="utf-8") as file:
        feature_config = json.load(file)

    input_features = feature_config["all_input_features"]

    X_example = df[input_features].head(1)

    # ---------------------------------------------------------
    # 7. Generate model output for signature inference
    # ---------------------------------------------------------
    predictions = pipeline.predict(X_example)

    # ---------------------------------------------------------
    # 8. Infer MLflow signature
    # ---------------------------------------------------------
    signature = infer_signature(
        X_example,
        predictions,
    )

    # ---------------------------------------------------------
    # 9. Start MLflow run
    # ---------------------------------------------------------
    with mlflow.start_run(
        run_name="production_pipeline_registration_v2"
    ) as run:

        # Model metadata
        mlflow.log_param(
            "model_type",
            "RandomForestClassifier",
        )

        mlflow.log_param(
            "pipeline_type",
            "sklearn.Pipeline",
        )

        mlflow.log_param(
            "sklearn_version",
            "1.7.2",
        )

        mlflow.log_param(
            "input_feature_count",
            len(input_features),
        )

        mlflow.log_param(
            "source_artifact",
            str(MODEL_PATH),
        )

        # Task 2 metrics
        mlflow.log_metric(
            "validation_f1",
            0.1489,
        )

        mlflow.log_metric(
            "validation_roc_auc",
            0.6474,
        )

        mlflow.log_metric(
            "validation_pr_auc",
            0.1029,
        )

        mlflow.log_metric(
            "test_f1",
            0.0770,
        )

        mlflow.log_metric(
            "test_roc_auc",
            0.4003,
        )

        mlflow.log_metric(
            "test_pr_auc",
            0.0555,
        )

        # -----------------------------------------------------
        # Log and register the exact same trained pipeline
        # -----------------------------------------------------
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=signature,
            input_example=X_example,
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        print("=" * 60)
        print("MODEL REGISTRATION SUCCESSFUL")
        print("=" * 60)
        print(f"Run ID: {run.info.run_id}")
        print(f"Model URI: {model_info.model_uri}")
        print(f"Registered Model: {REGISTERED_MODEL_NAME}")
        print("Input features:", len(input_features))
        print("Signature:")
        print(signature)
        print("=" * 60)


if __name__ == "__main__":
    main()