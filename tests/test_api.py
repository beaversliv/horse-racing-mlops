import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.main import app,model_store
import pandas as pd
from src.config import (
    BASE_NUMERIC_FEATURES,
    HISTORICAL_FEATURES
)

#1. create a fake trained model
class FakePipeline:
    feature_names_in_ = np.array(['age', 'win_odds', 'weight_pounds'])
    def predict_proba(self, X):
        # Return predictable probabilities for testing
        probabilities = np.array(
            [0.2 + 0.1 * i for i in range(len(X))]
        )
        return np.column_stack([
            1-probabilities, probabilities
        ])

# 2. Create a reusable API client
@pytest.fixture
def client(feature_store):
    # Start FastAPI without running its real model-loading lifespan.
    # Inject the fake model into the store instead.
    model_store["pipeline"] = FakePipeline()
    model_store["feature_store"] = feature_store
    try:
        yield TestClient(app)
    finally:
        model_store.clear()

# 3. Create example request data
@pytest.fixture
def sample_request():

    return {
        "race_id": "race_001",
        "runners": [
            {
                "horse_id": "horse_001",
                "jockey_id": "jockey_001",
                "trainer_id": "trainer_001",
                "added_money": 5000,
                "age": 4,
                "distance_yards": 1200,
                "num_places": 1,
                "num_runners": 2,
                "overweight": 0,
                "place_odds": 1.5,
                "stall": 1,
                "weight_pounds": 120,
                "win_odds": 2.5
            },
            {
                "horse_id": "horse_002",
                "jockey_id": "jockey_002",
                "trainer_id": "trainer_002",
                "added_money": 5000,
                "age": 5,
                "distance_yards": 1200,
                "num_places": 1,
                "num_runners": 2,
                "overweight": 0,
                "place_odds": 2.0,
                "stall": 2,
                "weight_pounds": 125,
                "win_odds": 3.5
            }
        ]
    }
@pytest.fixture
def feature_store():

    return {
        "jockey": pd.DataFrame({
            "jockey_id": ["jockey_001", "jockey_002"],
            "jockey_prev_races": [10, 20],
            "jockey_prev_wins": [3, 5]
        }),

        "trainer": pd.DataFrame({
            "trainer_id": ["trainer_001", "trainer_002"],
            "trainer_prev_races": [100, 200],
            "trainer_prev_wins": [20, 30]
        }),

        "global_win_rate": 0.1
    }

# 4. Test home endpoint
def test_home(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Horse Racing API is running"
    }
# 5. Test health endpoint
def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

# 6. Test prediction endpoint
def test_predict(client, sample_request):
    # lets Python simulate that HTTP request directly.
    response = client.post("/predict", json=sample_request)

    assert response.status_code == 200

    data = response.json()

    assert data["race_id"] == "race_001"
    assert len(data["predictions"]) == 2

    probabilities = [
        runner["win_probability"]
        for runner in data["predictions"]
    ]

    assert sum(probabilities) == pytest.approx(1.0)
    assert all(0 <= p <= 1 for p in probabilities)

# 7. Test missing features
def test_missing_feature(client, sample_request):

    del sample_request["runners"][0]["age"]

    response = client.post("/predict", json=sample_request)

    assert response.status_code == 422

    data = response.json()

    assert any(
        error["loc"] == ["body", "runners", 0, "age"]
        and error["type"] == "missing"
        for error in data["detail"]
    )

def test_invalid_feature_type(client,sample_request):
    sample_request["runners"][0]["age"] = "unknown"

    response = client.post("/predict", json=sample_request)

    assert response.status_code == 422

def test_feature_order(client, sample_request, monkeypatch):

    # Reverse the order of fields without removing any fields
    runner = sample_request["runners"][0]

    sample_request["runners"][0] = dict(
        reversed(list(runner.items()))
    )

    captured = {}

    def fake_predict_proba(X):

        captured["X"] = X.copy()

        probabilities = np.array([0.2, 0.3])

        return np.column_stack([
            1 - probabilities,
            probabilities
        ])

    monkeypatch.setattr(
        model_store["pipeline"],
        "predict_proba",
        fake_predict_proba
    )

    response = client.post(
        "/predict",
        json=sample_request
    )

    assert response.status_code == 200, response.json()

    expected_features = (
        BASE_NUMERIC_FEATURES + HISTORICAL_FEATURES
    )

    assert captured["X"].columns.tolist() == expected_features