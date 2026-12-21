
from pathlib import Path

import pandas as pd
import yaml

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def prepare_data():

    with open("params.yaml") as file:
        params = yaml.safe_load(file)["prepare"]

    dataset = load_breast_cancer()

    df = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    df["target"] = dataset.target

    # Data quality validation
    if df.isnull().any().any():
        raise ValueError("Missing values detected")

    if df.duplicated().any():
        raise ValueError("Duplicate rows detected")

    if df.shape[1] != 31:
        raise ValueError("Invalid number of columns")

    if set(df["target"].unique()) != {0, 1}:
        raise ValueError("Invalid target values")

    train, test = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df["target"]
    )

    Path("data").mkdir(exist_ok=True)

    df.to_csv("data/raw.csv", index=False)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

    print("DATA PREPARATION COMPLETED")
    print("Total samples:", len(df))
    print("Training samples:", len(train))
    print("Testing samples:", len(test))
    print("Number of features:", df.shape[1] - 1)

    return train, test


if __name__ == "__main__":
    prepare_data()
