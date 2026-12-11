import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from ml.data import apply_label, process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)

PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_PATH, "data", "census.csv")

CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

SAMPLE = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


@pytest.fixture(scope="module")
def data():
    """Load the census data once for all tests."""
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="module")
def split(data):
    """Split a sample of the data into train and test sets."""
    sample = data.sample(n=3000, random_state=42)
    return train_test_split(
        sample, test_size=0.20, random_state=42, stratify=sample["salary"]
    )


@pytest.fixture(scope="module")
def processed(split):
    """Process the train and test sets the same way train_model.py does."""
    train, test = split
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label="salary", training=True
    )
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )
    return X_train, y_train, X_test, y_test, encoder, lb


@pytest.fixture(scope="module")
def model(processed):
    """Train a model on the processed training data."""
    X_train, y_train, _, _, _, _ = processed
    return train_model(X_train, y_train)


def test_data_shape_and_columns(data):
    """
    The census data has the expected columns, no missing values and two salary classes.
    """
    assert data.shape[0] > 30000
    assert data.shape[1] == 15
    for col in CAT_FEATURES + ["salary"]:
        assert col in data.columns
    assert data.isnull().sum().sum() == 0
    assert set(data["salary"].unique()) == {"<=50K", ">50K"}


def test_split_and_process_data(split, processed):
    """
    The train/test split has the expected sizes, and process_data returns numpy arrays
    with matching row counts, binary labels and the same number of features for both sets.
    """
    train, test = split
    X_train, y_train, X_test, y_test, _, _ = processed
    assert len(train) == 2400
    assert len(test) == 600
    assert isinstance(X_train, np.ndarray)
    assert isinstance(y_train, np.ndarray)
    assert X_train.shape[0] == y_train.shape[0] == 2400
    assert X_test.shape[0] == y_test.shape[0] == 600
    assert X_train.shape[1] == X_test.shape[1]
    assert set(np.unique(y_train)) <= {0, 1}


def test_train_model_uses_expected_algorithm(model):
    """
    train_model returns a fitted RandomForestClassifier.
    """
    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "estimators_")
    assert model.n_estimators == 100


def test_inference_returns_binary_predictions(model, processed):
    """
    inference returns a numpy array with one 0/1 prediction per row.
    """
    _, _, X_test, _, _, _ = processed
    preds = inference(model, X_test)
    assert isinstance(preds, np.ndarray)
    assert preds.shape[0] == X_test.shape[0]
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics():
    """
    compute_model_metrics returns the expected precision, recall and F1 on known inputs.
    """
    y = np.array([1, 1, 0, 0, 1])
    preds = np.array([1, 0, 0, 1, 1])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(2 / 3)
    assert fbeta == pytest.approx(2 / 3)

    perfect = compute_model_metrics(np.array([0, 1, 1]), np.array([0, 1, 1]))
    assert perfect == (1.0, 1.0, 1.0)


def test_save_and_load_model(model, processed, tmp_path):
    """
    A model saved with save_model and read back with load_model gives the same predictions.
    """
    _, _, X_test, _, _, _ = processed
    path = os.path.join(tmp_path, "model.pkl")
    save_model(model, path)
    assert os.path.exists(path)
    loaded = load_model(path)
    assert isinstance(loaded, RandomForestClassifier)
    np.testing.assert_array_equal(inference(model, X_test), inference(loaded, X_test))


def test_performance_on_categorical_slice(model, split, processed):
    """
    performance_on_categorical_slice returns three metrics between 0 and 1.
    """
    _, test = split
    _, _, _, _, encoder, lb = processed
    metrics = performance_on_categorical_slice(
        test, "sex", "Female", CAT_FEATURES, "salary", encoder, lb, model
    )
    assert len(metrics) == 3
    for value in metrics:
        assert 0.0 <= value <= 1.0


def test_apply_label():
    """
    apply_label turns a 0/1 prediction into the salary string.
    """
    assert apply_label(np.array([1])) == ">50K"
    assert apply_label(np.array([0])) == "<=50K"


def test_api_get_root():
    """
    GET / returns status 200 and the welcome message.
    """
    from main import app

    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {"message": "Hello from the API!"}


def test_api_post_inference():
    """
    POST /data/ returns status 200 and a valid salary prediction.
    """
    from main import app

    client = TestClient(app)
    r = client.post("/data/", json=SAMPLE)
    assert r.status_code == 200
    assert r.json()["result"] in {"<=50K", ">50K"}

    high_earner = dict(SAMPLE, **{
        "age": 52,
        "education": "Doctorate",
        "education-num": 16,
        "capital-gain": 99999,
        "hours-per-week": 60,
    })
    r = client.post("/data/", json=high_earner)
    assert r.status_code == 200
    assert r.json()["result"] == ">50K"
