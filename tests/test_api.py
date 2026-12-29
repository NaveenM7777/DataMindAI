"""
Tests for the FastAPI backend, using FastAPI's TestClient
(no server needs to be running).
"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.store import store

client = TestClient(app)


def _csv_bytes(n=120, regression=False):

    rng = np.random.default_rng(0)

    df = pd.DataFrame({
        "age": rng.integers(18, 70, n),
        "income": rng.normal(50000, 12000, n).round(0),
        "city": rng.choice(["Chennai", "Mumbai", "Delhi"], n),
    })

    if regression:

        df["price"] = df["income"] * 0.8 + df["age"] * 100 + rng.normal(0, 500, n)

    else:

        df["approved"] = np.where(df["income"] + df["age"] * 300 > 62000, "yes", "no")

    return df.to_csv(index=False).encode()


def _upload(content, name="data.csv"):

    return client.post("/datasets/upload", files={"file": (name, content, "text/csv")})


@pytest.fixture(autouse=True)
def _clean_store():

    store.clear()

    yield

    store.clear()


@pytest.fixture
def dataset_id():

    return _upload(_csv_bytes()).json()["dataset_id"]


@pytest.fixture
def model_id(dataset_id):

    response = client.post(f"/datasets/{dataset_id}/train", json={"target": "approved"})

    assert response.status_code == 201, response.text

    return response.json()["model_id"]


# ------------------------------ health ----------------------------------

def test_health():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# ------------------------------ upload ----------------------------------

def test_upload_csv_returns_dataset_info():

    response = _upload(_csv_bytes(50))

    body = response.json()

    assert response.status_code == 201
    assert body["rows"] == 50 and body["columns"] == 4
    assert {c["name"] for c in body["column_info"]} == {"age", "income", "city", "approved"}
    assert body["dataset_id"]


def test_upload_rejects_wrong_file_type():

    assert _upload(b"hello", "notes.txt").status_code == 400


def test_upload_rejects_empty_file():

    assert _upload(b"", "empty.csv").status_code == 400


def test_upload_rejects_file_without_data():

    assert _upload(b"a,b,c\n", "header_only.csv").status_code == 400


def test_get_dataset_and_unknown_dataset():

    dataset_id = _upload(_csv_bytes(30)).json()["dataset_id"]

    assert client.get(f"/datasets/{dataset_id}").status_code == 200
    assert client.get("/datasets/doesnotexist").status_code == 404


def test_preview_limits_rows(dataset_id):

    body = client.get(f"/datasets/{dataset_id}/preview?rows=3").json()

    assert len(body["rows"]) == 3
    assert "income" in body["rows"][0]


def test_summary(dataset_id):

    body = client.get(f"/datasets/{dataset_id}/summary").json()

    assert body["rows"] == 120
    assert body["missing_total"] == 0
    assert "age" in body["numeric_summary"]


# ------------------------------ training --------------------------------

def test_train_classification(dataset_id):

    response = client.post(f"/datasets/{dataset_id}/train", json={"target": "approved"})

    body = response.json()

    assert response.status_code == 201
    assert body["problem_type"] == "Classification"
    assert body["metrics"]["Accuracy"] > 0.7
    assert len(body["leaderboard"]) >= 1  # Quick Train = Logistic Regression only
    assert set(body["features"]) == {"age", "income", "city"}


def test_train_regression():

    dataset_id = _upload(_csv_bytes(150, regression=True)).json()["dataset_id"]

    response = client.post(f"/datasets/{dataset_id}/train", json={"target": "price"})

    body = response.json()

    assert response.status_code == 201
    assert body["problem_type"] == "Regression"
    assert body["metrics"]["R2 Score"] > 0.8


def test_train_unknown_dataset_is_404():

    assert client.post("/datasets/nope/train", json={"target": "x"}).status_code == 404


def test_train_unknown_target_is_422(dataset_id):

    response = client.post(f"/datasets/{dataset_id}/train", json={"target": "salary"})

    assert response.status_code == 422
    assert "not found" in response.json()["detail"]


def test_train_target_inside_features_is_422(dataset_id):

    response = client.post(
        f"/datasets/{dataset_id}/train",
        json={"target": "approved", "features": ["age", "approved"]},
    )

    assert response.status_code == 422


def test_train_invalid_test_size_is_422(dataset_id):

    response = client.post(
        f"/datasets/{dataset_id}/train", json={"target": "approved", "test_size": 0.9}
    )

    assert response.status_code == 422


def test_train_with_too_few_rows_is_422():

    dataset_id = _upload(_csv_bytes(6)).json()["dataset_id"]

    assert client.post(
        f"/datasets/{dataset_id}/train", json={"target": "approved"}
    ).status_code == 422


# ----------------------------- prediction -------------------------------

def test_model_schema_describes_input_form(model_id):

    body = client.get(f"/models/{model_id}").json()

    fields = {f["name"]: f for f in body["features"]}

    assert fields["age"]["type"] == "number" and fields["age"]["is_int"] is True
    assert fields["city"]["type"] == "category"
    assert fields["city"]["options"] == ["Chennai", "Delhi", "Mumbai"]


def test_predict_returns_class_and_probabilities(model_id):

    response = client.post(
        f"/models/{model_id}/predict",
        json={"values": {"age": 40, "income": 60000, "city": "Delhi"}},
    )

    body = response.json()

    assert response.status_code == 200
    assert body["prediction"] in {"yes", "no"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    assert body["warnings"] == []


def test_predict_high_income_is_approved(model_id):

    body = client.post(
        f"/models/{model_id}/predict",
        json={"values": {"age": 60, "income": 70000, "city": "Mumbai"}},
    ).json()

    assert body["prediction"] == "yes"


def test_predict_rejects_unknown_feature(model_id):

    response = client.post(f"/models/{model_id}/predict", json={"values": {"height": 170}})

    assert response.status_code == 422


def test_predict_rejects_unknown_category(model_id):

    response = client.post(f"/models/{model_id}/predict", json={"values": {"city": "Paris"}})

    assert response.status_code == 422
    assert "one of" in response.json()["detail"]


def test_predict_rejects_non_number(model_id):

    response = client.post(f"/models/{model_id}/predict", json={"values": {"age": "old"}})

    assert response.status_code == 422


def test_predict_warns_when_out_of_range_and_when_features_missing(model_id):

    body = client.post(
        f"/models/{model_id}/predict", json={"values": {"age": 500}}
    ).json()

    text = " ".join(body["warnings"])

    assert "outside the training range" in text
    assert "typical values used" in text


def test_predict_unknown_model_is_404():

    assert client.post("/models/nope/predict", json={"values": {}}).status_code == 404
