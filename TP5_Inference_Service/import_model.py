
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer

MODEL_NAME = "Breast Cancer Classifier"

# Load the existing champion from TP4
registry = Path(__file__).resolve().parent.parent / "TP4_Model_Registry"

mlflow.set_tracking_uri(
    "sqlite:///" + (registry / "mlflow.db").as_posix()
)

source = MlflowClient().get_model_version_by_alias(
    MODEL_NAME, "champion"
)

model = mlflow.sklearn.load_model(
    f"models:/{MODEL_NAME}@champion"
)

print(f"Source model loaded: version {source.version}")

# Connect to Docker MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Inference_Service")

X = load_breast_cancer().data[:5]
signature = infer_signature(X, model.predict(X))

with mlflow.start_run(run_name="import_champion"):
    mlflow.log_param("source_version", source.version)

    info = mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        signature=signature,
        input_example=X
    )

    registered = mlflow.register_model(
        info.model_uri, MODEL_NAME
    )

    client = MlflowClient()

    client.set_registered_model_alias(
        MODEL_NAME, "champion", registered.version
    )

    print(f"Registered version: {registered.version}")
    print("Champion alias assigned successfully")

print("MODEL TRANSFER COMPLETED")
