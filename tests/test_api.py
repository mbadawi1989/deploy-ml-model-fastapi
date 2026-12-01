"""Tests for the FastAPI application in main.py."""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

HIGH_INCOME = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 287927,
    "education": "Doctorate",
    "education-num": 16,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 60,
    "native-country": "United-States",
}

LOW_INCOME = {
    "age": 19,
    "workclass": "Private",
    "fnlgt": 168294,
    "education": "11th",
    "education-num": 7,
    "marital-status": "Never-married",
    "occupation": "Handlers-cleaners",
    "relationship": "Own-child",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 20,
    "native-country": "United-States",
}


def test_get_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to the Census Income Classifier API!"
    }


def test_post_predicts_above_50k():
    response = client.post("/model", json=HIGH_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": ">50K"}


def test_post_predicts_at_or_below_50k():
    response = client.post("/model", json=LOW_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": "<=50K"}


def test_post_rejects_missing_fields():
    response = client.post("/model", json={"age": 30})
    assert response.status_code == 422
