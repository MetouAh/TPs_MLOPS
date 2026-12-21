
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def train_model():

    with open("params.yaml") as file:
        config = yaml.safe_load(file)

    params = config["train"]

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    X_train = train.drop(columns=["target"])
    y_train = train["target"]

    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=params["C"],
            max_iter=params["max_iter"],
            random_state=params["random_state"]
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(y_test, predictions)
        ),
        "recall": float(
            recall_score(y_test, predictions)
        ),
        "f1": float(
            f1_score(y_test, predictions)
        )
    }

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    joblib.dump(model, "models/model.joblib")

    with open("reports/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("MODEL TRAINING COMPLETED")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    threshold = config["validation"]["min_f1"]

    if metrics["f1"] < threshold:
        raise ValueError("MODEL VALIDATION FAILED")

    print("MODEL VALIDATION PASSED")

    return model, metrics


if __name__ == "__main__":
    train_model()
