"""Unit tests for the ML functions in starter/ml."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

from starter.ml.config import CAT_FEATURES, DATA_PATH, LABEL
from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    load_artifact,
    save_artifact,
    train_model,
)


@pytest.fixture(scope="module")
def sample():
    data = pd.read_csv(DATA_PATH)
    return data.sample(n=1000, random_state=0)


@pytest.fixture(scope="module")
def processed(sample):
    return process_data(
        sample, categorical_features=CAT_FEATURES, label=LABEL, training=True
    )


@pytest.fixture(scope="module")
def model(processed):
    X, y, _, _ = processed
    return train_model(X, y)


def test_data_has_no_leading_spaces(sample):
    assert not any(c.startswith(" ") for c in sample.columns)
    assert not sample["workclass"].str.startswith(" ").any()


def test_process_data_returns_expected_types(sample, processed):
    X, y, encoder, lb = processed
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert isinstance(encoder, OneHotEncoder)
    assert isinstance(lb, LabelBinarizer)
    assert X.shape[0] == y.shape[0] == len(sample)
    assert set(np.unique(y)) <= {0, 1}


def test_train_model_returns_random_forest(model):
    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "classes_")


def test_inference_returns_binary_predictions(model, processed):
    X, _, _, _ = processed
    preds = inference(model, X)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (X.shape[0],)
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics_values():
    y = np.array([1, 0, 1, 1])
    preds = np.array([1, 0, 0, 1])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(2 / 3)
    assert fbeta == pytest.approx(0.8)


def test_save_and_load_artifact_roundtrip(model, processed, tmp_path):
    X, _, _, _ = processed
    path = tmp_path / "model.joblib"
    save_artifact(model, path)
    loaded = load_artifact(path)
    np.testing.assert_array_equal(inference(loaded, X), inference(model, X))


def test_compute_slice_metrics_one_row_per_value(model, processed, sample):
    _, _, encoder, lb = processed
    result = compute_slice_metrics(
        model, sample, "sex", CAT_FEATURES, LABEL, encoder, lb
    )
    assert set(result["value"]) == set(sample["sex"].unique())
    assert result["n_samples"].sum() == len(sample)
    metrics = result[["precision", "recall", "fbeta"]].to_numpy()
    assert ((metrics >= 0) & (metrics <= 1)).all()
