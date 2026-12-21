import numpy as np
from src.model import get_data_split, load_data


def test_data_shape_and_values():
    X, y = load_data()
    assert X.ndim == 2
    assert X.shape[0] == len(y)
    assert X.shape[1] == 30
    assert len(y) > 0
    assert np.isfinite(X).all()
    assert set(np.unique(y)).issubset({0, 1})


def test_split_shapes():
    X_train, X_test, y_train, y_test = get_data_split()
    assert len(X_train) > 0 and len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)