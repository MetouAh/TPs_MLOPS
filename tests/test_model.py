import numpy as np
from src.model import build_model, get_data_split


def test_training_and_predictions():
    X_train, X_test, y_train, y_test = get_data_split()
    model = build_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    assert len(predictions) == len(y_test)
    assert set(predictions).issubset({0, 1})
    assert np.isfinite(predictions).all()