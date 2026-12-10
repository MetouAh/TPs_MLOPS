from sklearn.metrics import accuracy_score
from src.model import build_model, get_data_split


def test_model_accuracy():
    X_train, X_test, y_train, y_test = get_data_split()
    model = build_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    assert acc >= 0.90