
import os
import sys
import json
import time
import subprocess
from pathlib import Path

import yaml
import joblib
import pandas as pd
import httpx
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient
from mlflow.models import infer_signature
from mlflow.exceptions import MlflowException


ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5002"
)

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8002"
)

PROMETHEUS_URL = os.getenv(
    "PROMETHEUS_URL",
    "http://127.0.0.1:9091"
)

MODEL_NAME = "Breast Cancer Classifier"


def run(command):
    print("\nRunning:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def wait_for_service(url, timeout=120):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        try:
            response = httpx.get(url, timeout=5)

            if response.status_code == 200:
                print("Service ready:", url)
                return

        except httpx.RequestError:
            pass

        time.sleep(3)

    raise RuntimeError(f"Service unavailable: {url}")


def validate_model():
    with open("reports/metrics.json") as file:
        metrics = json.load(file)

    with open("params.yaml") as file:
        config = yaml.safe_load(file)

    threshold = config["validation"]["min_f1"]

    if metrics["f1"] < threshold:
        raise ValueError("Model validation failed")

    print("Model validated")
    print("F1-score:", metrics["f1"])

    return metrics, config


def register_model(metrics, config):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("TP7_Final_Pipeline")

    model = joblib.load("models/model.joblib")

    data = pd.read_csv("data/test.csv")

    X = data.drop(columns=["target"]).head(5)

    signature = infer_signature(
        X,
        model.predict(X)
    )

    with mlflow.start_run(run_name="automated_pipeline"):
        mlflow.log_params(config["train"])
        mlflow.log_params(config["prepare"])
        mlflow.log_metrics(metrics)

        mlflow.log_artifact("params.yaml")
        mlflow.log_artifact("dvc.lock")
        mlflow.log_artifact("reports/metrics.json")

        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=X
        )

        registered = mlflow.register_model(
            info.model_uri,
            MODEL_NAME
        )

        client = MlflowClient()

        client.set_registered_model_alias(
            MODEL_NAME,
            "candidate",
            registered.version
        )

        client.set_model_version_tag(
            MODEL_NAME,
            registered.version,
            "validation_status",
            "passed"
        )

        print("Registered version:", registered.version)

        return registered.version


def smoke_tests():
    health = httpx.get(
        f"{API_URL}/health",
        timeout=30
    )

    health.raise_for_status()

    assert health.json()["status"] == "healthy"

    data = pd.read_csv("data/test.csv")

    features = (
        data.drop(columns=["target"])
        .iloc[0]
        .tolist()
    )

    response = httpx.post(
        f"{API_URL}/predict",
        json={"features": features},
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert 0 <= result["probability"] <= 1

    print("Prediction test passed:", result)

    invalid = httpx.post(
        f"{API_URL}/predict",
        json={"features": [1, 2, 3]},
        timeout=30
    )

    assert invalid.status_code == 422

    print("Invalid input test passed")

    metrics = httpx.get(
        f"{API_URL}/metrics",
        timeout=30
    )

    metrics.raise_for_status()

    assert "api_requests_total" in metrics.text
    assert "ml_predictions_total" in metrics.text

    print("Metrics test passed")


def check_prometheus():
    deadline = time.monotonic() + 60

    while time.monotonic() < deadline:
        try:
            response = httpx.get(
                f"{PROMETHEUS_URL}/api/v1/query",
                params={
                    "query": 'up{job="ml-inference-api"}'
                },
                timeout=5
            )

            response.raise_for_status()

            results = response.json()["data"]["result"]

            if results and all(
                item["value"][1] == "1"
                for item in results
            ):
                print("Prometheus target UP")
                return

        except httpx.HTTPError:
            pass

        time.sleep(5)

    raise RuntimeError("Prometheus target unavailable")


def deploy_model(version):
    client = MlflowClient()

    previous_version = None

    try:
        previous = client.get_model_version_by_alias(
            MODEL_NAME,
            "champion"
        )
        previous_version = previous.version

    except MlflowException as exc:
        if (
        exc.error_code in (
            "RESOURCE_DOES_NOT_EXIST",
            "INVALID_PARAMETER_VALUE"
        )
        and "alias champion not found" in str(exc).lower()
    ):
            print("No previous champion. First deployment.")
    else:
        raise
    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        version
    )

    try:
        run([
            "docker", "compose", "up", "-d",
            "--force-recreate", "api"
        ])

        run([
            "docker", "compose", "up", "-d",
            "prometheus"
        ])

        wait_for_service(f"{API_URL}/health")

        smoke_tests()

        check_prometheus()

    except Exception:
        print("Deployment validation failed")

        if previous_version is not None:
            client.set_registered_model_alias(
                MODEL_NAME,
                "champion",
                previous_version
            )

            run([
                "docker", "compose", "up", "-d",
                "--force-recreate", "api"
            ])

            wait_for_service(f"{API_URL}/health")

            print("Rollback completed")

        else:
            client.delete_registered_model_alias(
                MODEL_NAME,
                "champion"
            )

            run(["docker", "compose", "stop", "api"])

        raise

    print("Champion deployment validated")


def run_pipeline():
    print("===== TP7 AUTOMATED MLOPS PIPELINE =====")

    # Step 1: Reproduce training pipeline
    run([sys.executable, "-m", "dvc", "repro"])

    # Step 2: Automated tests
    run([sys.executable, "-m", "pytest", "tests/", "-v"])

    # Step 3: Model validation
    metrics, config = validate_model()

    # Step 4: Start MLflow
    run(["docker", "compose", "build"])

    run([
        "docker", "compose", "up", "-d", "mlflow"
    ])

    wait_for_service(f"{TRACKING_URI}/health")

    # Step 5: Register candidate model
    version = register_model(metrics, config)

    # Step 6: Deploy and validate champion
    deploy_model(version)

    # Step 7: Data drift monitoring
    run([sys.executable, "drift_detection.py"])

    print("\n======================================")
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("Model version:", version)
    print("F1-score:", metrics["f1"])
    print("API:", API_URL)
    print("MLflow:", TRACKING_URI)
    print("Prometheus:", PROMETHEUS_URL)
    print("======================================")


if __name__ == "__main__":
    run_pipeline()
