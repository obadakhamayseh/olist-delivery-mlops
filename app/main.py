from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from src.config import load_config
from src.prediction import predict


config = load_config()

app = FastAPI(
    title="Olist Delivery Prediction API",
    description="Inference API for predicting late delivery orders.",
    version=config["project"]["version"],
)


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
# Response Schema
# ============================================================

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    model_version: str
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


# ============================================================
# Health Check
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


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
# Single Prediction
# ============================================================

@app.post("/predict", response_model=PredictionResponse)
def predict_order(order: OrderInput):

    try:
        result = predict(order.model_dump())

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc


# ============================================================
# Batch Prediction
# ============================================================

@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(orders: list[OrderInput]):

    predictions = []

    for order in orders:
        try:
            result = predict(order.model_dump())
            predictions.append(result)

        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=str(exc),
            ) from exc

        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Prediction failed.",
            ) from exc

    return {
        "predictions": predictions
    }