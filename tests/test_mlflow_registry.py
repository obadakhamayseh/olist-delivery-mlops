import mlflow


MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MODEL_URI = "models:/olist_delivery_model/2"


def test_registered_model_loads():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model = mlflow.sklearn.load_model(MODEL_URI)

    assert model is not None