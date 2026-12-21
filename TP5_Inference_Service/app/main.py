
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
