import mlflow
from mlflow import MlflowClient

MODEL_NAME = "Breast Cancer Classifier"
TRACKING_URI = "sqlite:///mlflow.db"
MIN_ACCURACY = 0.90
MIN_F1 = 0.90


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise RuntimeError("No registered model version found")

    latest = max(versions, key=lambda v: int(v.version))
    run = client.get_run(latest.run_id)

    accuracy = float(run.data.metrics["accuracy"])
    f1 = float(run.data.metrics["f1_score"])

    print(f"Version: {latest.version} | Accuracy: {accuracy:.4f} | F1: {f1:.4f}")

    if accuracy >= MIN_ACCURACY and f1 >= MIN_F1:
        client.set_registered_model_alias(MODEL_NAME, "candidate", latest.version)
        print("Validation passed: candidate alias assigned.")
    else:
        print("Validation failed: promotion rejected.")


if __name__ == "__main__":
    main()