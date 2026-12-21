
import json

import joblib
import pandas as pd
import yaml
import numpy as np


def test_data_quality():
    data = pd.read_csv("data/raw.csv")

    assert len(data) == 569
    assert data.shape[1] == 31
    assert not data.isnull().any().any()
    assert not data.duplicated().any()
    assert set(data["target"].unique()) == {0, 1}


def test_data_split():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    assert len(train) == 455
    assert len(test) == 114
    assert len(train) + len(test) == 569


def test_no_data_leakage():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    overlap = train.merge(test)

    assert overlap.empty


def test_model_performance():
    with open("reports/metrics.json") as file:
        metrics = json.load(file)

    with open("params.yaml") as file:
        params = yaml.safe_load(file)

    assert metrics["f1"] >= params["validation"]["min_f1"]
    assert 0 <= metrics["accuracy"] <= 1


def test_model_prediction():
    model = joblib.load("models/model.joblib")

    data = pd.read_csv("data/test.csv")
    features = data.drop(columns=["target"]).head(5)

    predictions = model.predict(features)

    assert len(predictions) == 5
    assert set(predictions).issubset({0, 1})


def test_prediction_probabilities():
    model = joblib.load("models/model.joblib")

    data = pd.read_csv("data/test.csv")
    features = data.drop(columns=["target"]).head(5)

    probabilities = model.predict_proba(features)

    assert probabilities.shape == (5, 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1)
