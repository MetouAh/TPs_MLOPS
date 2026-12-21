from pathlib import Path
import joblib
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

with open("params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)["train"]

df = pd.read_csv("data/processed/train.csv")
X = df.drop(columns=["target"])
y = df["target"]

model = Pipeline([
    ("scaler", StandardScaler()),
    (
        "classifier",
        LogisticRegression(
            C=params["C"],
            max_iter=params["max_iter"],
            random_state=params["random_state"],
        ),
    ),
])

model.fit(X, y)
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.joblib")
print("Entraînement terminé.")