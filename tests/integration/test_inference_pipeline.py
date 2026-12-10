import numpy as np
import pytest
import pandas as pd

from src.inference import predict, load_model
from src.feature_store import load_feature_store
from src.preprocessing import prepare_inference_data
from src.config import (
    BASE_NUMERIC_FEATURES,
    HISTORICAL_FEATURES
)

@pytest.fixture(scope="module")
def model():
    return load_model("models/model.joblib")

@pytest.fixture(scope="module")
def feature_store():
    return load_feature_store("data/features")

@pytest.fixture(scope="module")
def raw_df():

    df = pd.read_csv("data/raw/test.csv")
    race_ids = df["race_id"].drop_duplicates().head(5)

    return df[df["race_id"].isin(race_ids)].copy()

def test_model_feature_compatibility(
    raw_df, model, feature_store
):

    X = prepare_inference_data(raw_df, feature_store)

    expected_features = (
        BASE_NUMERIC_FEATURES + HISTORICAL_FEATURES
    )

    assert X.columns.tolist() == expected_features

    assert X.shape[1] == model.n_features_in_

    assert X.columns.tolist() == list(
        model.feature_names_in_
    )

def test_inference_pipeline(
    raw_df, model, feature_store
):

    result = predict(raw_df, model, feature_store)

    assert not result.empty

    assert len(result) == len(raw_df)

    assert result.columns.tolist() == [
        "race_id",
        "horse_id",
        "win_probability"
    ]

    assert np.isfinite(
        result["win_probability"]
    ).all()

    assert result["win_probability"].between(0, 1).all()

def test_race_probability_sum(
    raw_df, model, feature_store
):

    result = predict(raw_df, model, feature_store)

    race_sums = (
        result.groupby("race_id")["win_probability"]
        .sum()
    )

    np.testing.assert_allclose(
        race_sums.to_numpy(),
        np.ones(len(race_sums)),
        atol=1e-8
    )

def test_runner_identity(
    raw_df, model, feature_store
):

    result = predict(raw_df, model, feature_store)

    expected = raw_df[
        ["race_id", "horse_id"]
    ].reset_index(drop=True)

    actual = result[
        ["race_id", "horse_id"]
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        actual,
        expected
    )

def test_prediction_reproducibility(
    raw_df, model, feature_store
):

    result_1 = predict(raw_df, model, feature_store)

    result_2 = predict(raw_df, model, feature_store)

    pd.testing.assert_frame_equal(
        result_1,
        result_2
    )