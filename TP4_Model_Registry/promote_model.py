import mlflow
from mlflow import MlflowClient

MODEL_NAME = "Breast Cancer Classifier"
TRACKING_URI = "sqlite:///mlflow.db"


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    candidate = client.get_model_version_by_alias(MODEL_NAME, "candidate")
    print(f"Candidate version: {candidate.version}")

    # مراجعة واعتماد قبل الترقية إلى champion
    client.set_registered_model_alias(MODEL_NAME, "champion", candidate.version)
    print("Champion alias updated.")

    model_uri = f"models:/{MODEL_NAME}@champion"
    model = mlflow.pyfunc.load_model(model_uri)
    print(f"Production model loaded: {model_uri} ({type(model).__name__})")


if __name__ == "__main__":
    main()