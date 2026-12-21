import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAME = "Breast Cancer Classifier"
TRACKING_URI = "sqlite:///mlflow.db"


def main(c_value: float = 10.0, max_iter: int = 1000) -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("Model_Registry_Lab")

    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        random_state=42,
        stratify=data.target,
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(C=c_value, max_iter=max_iter, random_state=42),
            ),
        ]
    )

    with mlflow.start_run() as run:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        acc = float(accuracy_score(y_test, pred))
        f1 = float(f1_score(y_test, pred))

        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("C", c_value)
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        mlflow.sklearn.log_model(sk_model=model, artifact_path="model")

        model_uri = f"runs:/{run.info.run_id}/model"
        registered = mlflow.register_model(model_uri, MODEL_NAME)

        client = MlflowClient()
        client.update_model_version(
            name=MODEL_NAME,
            version=registered.version,
            description=f"LogisticRegression (C={c_value}) - acc={acc:.4f}, f1={f1:.4f}",
        )

        print(f"Registered version: {registered.version}")
        print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}")


if __name__ == "__main__":
    main(c_value=10.0, max_iter=1000)