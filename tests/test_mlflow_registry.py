import mlflow
import pytest

from src.config import load_config

config = load_config()
tracking_uri = config["mlflow"]["tracking_uri"]
model_name = config["mlflow"]["registered_model_name"]
model_version = config["mlflow"]["model_version"]
model_uri = f"models:/{model_name}/{model_version}"


@pytest.mark.integration
@pytest.mark.mlflow
def test_registered_model_loads():
    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.sklearn.load_model(model_uri)
    assert model is not None
    assert hasattr(model, "predict")


@pytest.mark.integration
@pytest.mark.mlflow
def test_registered_model_version_is_correct():
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()
    mv = client.get_model_version(name=model_name, version=str(model_version))
    assert mv.name == model_name
    assert str(mv.version) == str(model_version)
