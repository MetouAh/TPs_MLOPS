from sklearn.metrics import accuracy_score
from src.model import build_model, get_data_split


def main():
    X_train, X_test, y_train, y_test = get_data_split()
    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")


if __name__ == "__main__":
    main()