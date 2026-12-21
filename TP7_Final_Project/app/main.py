
import os
import time
import mlflow
import mlflow.sklearn
import numpy as np

from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

REGISTRY = Path(__file__).resolve().parents[2] / "TP4_Model_Registry"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///" + (REGISTRY / "mlflow.db").as_posix()
)

MODEL_NAME = os.getenv(
    "MODEL_NAME", "Breast Cancer Classifier"
)

MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    mlflow.set_tracking_uri(TRACKING_URI)

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    model = mlflow.sklearn.load_model(model_uri)

    print(f"Model loaded: {model_uri}")

    yield


app = FastAPI(
    title="Breast Cancer Inference API",
    version="1.0.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ..., min_length=30, max_length=30
    )


@app.get("/")
def home():
    return {"message": "Inference API is running"}


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(503, "Model not loaded")

    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "alias": MODEL_ALIAS
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(503, "Model unavailable")

    start = time.perf_counter()

    try:
        features = np.array(
            request.features, dtype=float
        ).reshape(1, -1)

        prediction = int(model.predict(features)[0])
        probability = float(
            model.predict_proba(features)[0].max()
        )

        latency = (time.perf_counter() - start) * 1000

        return {
            "prediction": prediction,
            "label": "malignant" if prediction == 0 else "benign",
            "probability": probability,
            "latency_ms": round(latency, 3)
        }

    except Exception as exc:
        raise HTTPException(500, str(exc))



# TP6 - Monitoring and observability

import logging
import json

from fastapi import Request
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)
from starlette.responses import Response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ml-api")

REQUESTS = Counter(
    "api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status"]
)

LATENCY = Histogram(
    "api_request_duration_seconds",
    "Request processing duration"
)

PREDICTIONS = Counter(
    "ml_predictions_total",
    "Total successful ML predictions"
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    start = time.perf_counter()
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code

        if request.url.path == "/predict" and status == 200:
            PREDICTIONS.inc()

        return response

    finally:
        duration = time.perf_counter() - start

        if request.url.path != "/metrics":
            REQUESTS.labels(
                request.method,
                request.url.path,
                str(status)
            ).inc()

            LATENCY.observe(duration)

            logger.info(json.dumps({
                "method": request.method,
                "endpoint": request.url.path,
                "status": status,
                "latency_ms": round(duration * 1000, 3)
            }))


@app.get("/metrics")
def metrics():
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
