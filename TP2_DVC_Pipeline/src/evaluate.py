import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

test = pd.read_csv("data/processed/test.csv")
X_test = test.drop(columns=["target"])
y_test = test["target"]

model = joblib.load("models/model.joblib")
predictions = model.predict(X_test)

metrics = {
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(precision_score(y_test, predictions)),
    "recall": float(recall_score(y_test, predictions)),
    "f1_score": float(f1_score(y_test, predictions)),
}

Path("reports").mkdir(exist_ok=True)
with open("reports/metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print(metrics)