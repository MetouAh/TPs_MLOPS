
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import ks_2samp
from sklearn.datasets import load_breast_cancer

np.random.seed(42)

Path("data").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# Reference data
dataset = load_breast_cancer()
reference = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

# Simulated production data
production = reference.copy()

# Artificial drift
production["mean radius"] *= 1.30
production["mean texture"] *= 1.25
production["mean area"] *= 1.40

reference.to_csv("data/reference.csv", index=False)
production.to_csv("data/production.csv", index=False)

# Statistical drift detection
results = []

for feature in reference.columns:

    statistic, p_value = ks_2samp(
        reference[feature],
        production[feature]
    )

    drift = p_value < 0.05

    results.append({
        "feature": feature,
        "reference_mean": reference[feature].mean(),
        "production_mean": production[feature].mean(),
        "ks_statistic": statistic,
        "p_value": p_value,
        "drift_detected": drift
    })

report = pd.DataFrame(results)

report.to_csv(
    "reports/drift_report.csv",
    index=False
)

detected = report[report["drift_detected"]]

print("\n===== DATA DRIFT REPORT =====")
print("Total features:", len(report))
print("Features with drift:", len(detected))
print("Drift percentage:", len(detected) / len(report) * 100)

print("\nDetected drift:")
print(detected.to_string(index=False))

if len(detected) > 0:
    print("\nALERT: Potential data drift detected")
    print("ACTION: Investigate data and model performance")
else:
    print("\nNo significant drift detected")

print("\nReport saved: reports/drift_report.csv")
