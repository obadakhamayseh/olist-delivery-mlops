import time
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict

from src.config import load_config
from src.monitoring import metrics_tracker
from src.prediction import predict

config = load_config()

app = FastAPI(
    title="Olist Delivery Prediction API",
    description="Inference API for predicting late delivery orders with runtime monitoring.",
    version=config["project"]["version"],
)


# ============================================================
# Request Validation Exception Handler
# ============================================================


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    if request.url.path.startswith("/predict"):
        metrics_tracker.record_request(
            success=False, latency_ms=0.0, error_type="validation"
        )
    return await request_validation_exception_handler(request, exc)


# ============================================================
# Input Schema
# ============================================================


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_count: float
    total_price: float
    avg_price: float
    total_freight: float
    unique_product_count: float
    unique_seller_count: float
    payment_count: float
    total_payment_value: float
    max_payment_installments: float

    customer_zip_code_prefix: int
    customer_state: str
    primary_payment_type: str
    customer_city: str

    order_purchase_timestamp: datetime
    order_estimated_delivery_date: datetime


# ============================================================
# Prediction Response Schemas
# ============================================================


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    model_version: str
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


# ============================================================
# Monitoring Metrics Response Schemas
# ============================================================


class RequestMetrics(BaseModel):
    total: int
    successful: int
    errors: int
    error_rate: float
    validation_errors: int
    prediction_errors: int


class LatencyMetrics(BaseModel):
    last_ms: float
    average_ms: float
    max_ms: float


class PredictionMetrics(BaseModel):
    total: int
    class_0: int
    class_1: int
    class_0_ratio: float
    class_1_ratio: float
    average_probability: float
    distribution_by_hour: dict[str, dict[str, int]]


class DriftMetrics(BaseModel):
    status: str
    score: float
    threshold: float
    reference_class_1_ratio: float
    current_class_1_ratio: float


class AlertMetrics(BaseModel):
    high_latency: bool
    high_error_rate: bool
    prediction_distribution_drift: bool


class MetricsResponse(BaseModel):
    requests: RequestMetrics
    latency: LatencyMetrics
    predictions: PredictionMetrics
    drift: DriftMetrics
    alerts: AlertMetrics
    model_version: str


# ============================================================
# Health Check
# ============================================================


@app.get("/health")
def health():
    return {"status": "healthy"}


# ============================================================
# Model Information
# ============================================================


@app.get("/model-info")
def model_info():
    return {
        "model_name": config["model"]["name"],
        "model_version": config["model"]["version"],
    }


# ============================================================
# Monitoring Metrics Endpoint
# ============================================================


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    return metrics_tracker.get_metrics()


# ============================================================
# Single Prediction
# ============================================================


@app.post("/predict", response_model=PredictionResponse)
def predict_order(order: OrderInput):
    start_time = time.perf_counter()
    try:
        raw_order = order.model_dump()
        result = predict(raw_order)
        latency_ms = (time.perf_counter() - start_time) * 1000

        metrics_tracker.record_request(success=True, latency_ms=latency_ms)
        metrics_tracker.record_prediction(
            prediction=result["prediction"],
            probability=result["probability"],
            latency_ms=result["latency_ms"],
            order_data=raw_order,
        )

        return result

    except ValueError as exc:
        latency_ms = (time.perf_counter() - start_time) * 1000
        metrics_tracker.record_request(
            success=False, latency_ms=latency_ms, error_type="validation"
        )
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        latency_ms = (time.perf_counter() - start_time) * 1000
        metrics_tracker.record_request(
            success=False, latency_ms=latency_ms, error_type="server_error"
        )
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc


# ============================================================
# Batch Prediction
# ============================================================


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(orders: list[OrderInput]):
    start_time = time.perf_counter()
    predictions = []

    for order in orders:
        try:
            raw_order = order.model_dump()
            result = predict(raw_order)
            predictions.append(result)

            metrics_tracker.record_prediction(
                prediction=result["prediction"],
                probability=result["probability"],
                latency_ms=result["latency_ms"],
                order_data=raw_order,
            )

        except ValueError as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000
            metrics_tracker.record_request(
                success=False, latency_ms=latency_ms, error_type="validation"
            )
            raise HTTPException(
                status_code=400,
                detail=str(exc),
            ) from exc

        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000
            metrics_tracker.record_request(
                success=False, latency_ms=latency_ms, error_type="server_error"
            )
            raise HTTPException(
                status_code=500,
                detail="Prediction failed.",
            ) from exc

    latency_ms = (time.perf_counter() - start_time) * 1000
    metrics_tracker.record_request(success=True, latency_ms=latency_ms)

    return {"predictions": predictions}
