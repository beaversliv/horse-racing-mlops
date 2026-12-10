import numpy as np
import pandas as pd
import pytest

from src.inference import predict, normalize_probabilities

def test_normalize_probabilities():
    df = pd.DataFrame({
        "race_id": ["R001", "R001", "R002", "R002"],
        "horse_id": ["H001", "H002", "H003", "H004"],
        "win_probability": [0.2, 0.3, 0.1, 0.3]
    })

    normalized_df = normalize_probabilities(df)

    assert np.isclose(normalized_df[normalized_df["race_id"] == "R001"]["win_probability"].sum(), 1.0)
    assert np.isclose(normalized_df[normalized_df["race_id"] == "R002"]["win_probability"].sum(), 1.0)

class MockModel:

    def predict_proba(self, X):

        return np.array([
            [0.6, 0.4],
            [0.7, 0.3],
            [0.9, 0.1]
        ])

@pytest.fixture
def raw_df():

    return pd.DataFrame({
        "race_id": ["R001", "R001", "R001"],
        "horse_id": ["H001", "H002", "H003"],
        "age": [4, 5, 6]
    })


@pytest.fixture
def mock_preprocessing(monkeypatch):

    def fake_prepare_inference_data(df, feature_store):

        return df[["age"]].copy()

    monkeypatch.setattr(
        "src.inference.prepare_inference_data",
        fake_prepare_inference_data
    )

def test_predict_probabilities(raw_df, mock_preprocessing):

    model = MockModel()

    result = predict(
        raw_df,
        model,
        feature_store={}
    )

    expected = [0.5, 0.375, 0.125]

    np.testing.assert_allclose(
        result["win_probability"],
        expected
    )

def test_predict_output(raw_df, mock_preprocessing):

    result = predict(
        raw_df,
        MockModel(),
        feature_store={}
    )

    assert result.columns.tolist() == [
        "race_id",
        "horse_id",
        "win_probability"
    ]

    assert len(result) == len(raw_df)

def test_probability_range(raw_df, mock_preprocessing):

    result = predict(
        raw_df,
        MockModel(),
        feature_store={}
    )

    assert result["win_probability"].between(0, 1).all()

def test_runner_identity(raw_df, mock_preprocessing):

    result = predict(
        raw_df,
        MockModel(),
        feature_store={}
    )

    assert result["horse_id"].tolist() == (
        raw_df["horse_id"].tolist()
    )

    assert result["race_id"].tolist() == (
        raw_df["race_id"].tolist()
    )