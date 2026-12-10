import pandas as pd
import numpy as np
from src.preprocessing import add_all_historical_win_features, prepare_inference_data
from src.config import BASE_NUMERIC_FEATURES, HISTORICAL_FEATURES
import pytest

def test_historical_features_do_not_use_current_result():

    df = pd.DataFrame({
        "date": pd.to_datetime([
            "2023-01-01",
            "2023-01-02",
            "2023-01-03",
        ]),
        "scheduled_time": ["12:00", "12:00", "12:00"],
        "race_id": [1, 2, 3],

        "horse_id": [10, 10, 10],
        "jockey_id": [20, 20, 20],
        "trainer_id": [30, 30, 30],

        "win_flag": [1, 0, 1],
    })

    result = add_all_historical_win_features(df)

    assert result.iloc[0]["horse_prev_races"] == 0
    assert result.iloc[1]["horse_prev_races"] == 1
    assert result.iloc[2]["horse_prev_races"] == 2

    assert result.iloc[0]["horse_prev_wins"] == 0
    assert result.iloc[1]["horse_prev_wins"] == 1
    assert result.iloc[2]["horse_prev_wins"] == 1

@pytest.fixture
def feature_store():
    return {
        "jockey": pd.DataFrame({
            "jockey_id": ["J001", "J002"],
            "jockey_prev_races": [10, 20],
            "jockey_prev_wins": [3, 5]
        }),

        "trainer": pd.DataFrame({
            "trainer_id": ["T001", "T002"],
            "trainer_prev_races": [100, 200],
            "trainer_prev_wins": [20, 30]
        }),

        "global_win_rate": 0.1
    }
@pytest.fixture
def raw_df():

    return pd.DataFrame({
        "race_id": ["R001", "R001"],
        "jockey_id": ["J001", "J002"],
        "trainer_id": ["T001", "T002"],
        "added_money": [5000, 5000],
        "age": [4, 5],
        "distance_yards": [1200, 1200],
        "num_places": [1, 1],
        "num_runners": [2, 2],
        "overweight": [0, 0],
        "place_odds": [1.5, 2.0],
        "stall": [1, 2],
        "weight_pounds": [120, 125],
        "win_odds": [2.0, 3.0]
    })
def test_known_entities(feature_store, raw_df):
    x = prepare_inference_data(raw_df, feature_store)
    assert x.iloc[0]["jockey_prev_races"] == 10
    assert x.iloc[0]["jockey_prev_wins"] == 3
    assert x.iloc[0]["jockey_win_rate"] == pytest.approx(0.3)

    assert x.iloc[0]["trainer_prev_races"] == 100
    assert x.iloc[0]["trainer_prev_wins"] == 20
    assert x.iloc[0]["trainer_win_rate"] == pytest.approx(0.2)

def test_unknown_entities(feature_store, raw_df):
    raw_df.loc[0, "jockey_id"] = "J999"
    raw_df.loc[0, "trainer_id"] = "T999"

    x = prepare_inference_data(raw_df, feature_store)

    assert x.iloc[0]["jockey_prev_races"] == 0
    assert x.iloc[0]["jockey_prev_wins"] == 0
    assert x.iloc[0]["jockey_win_rate"] == pytest.approx(0.1)

    assert x.iloc[0]["trainer_prev_races"] == 0
    assert x.iloc[0]["trainer_prev_wins"] == 0
    assert x.iloc[0]["trainer_win_rate"] == pytest.approx(0.1)

def test_feature_columns(raw_df, feature_store):

    X = prepare_inference_data(
        raw_df,
        feature_store
    )

    expected_features = (
        BASE_NUMERIC_FEATURES + HISTORICAL_FEATURES
    )

    assert X.columns.tolist() == expected_features
    assert X.shape == (2, 16)
def test_missing_numeric_values(raw_df, feature_store):

    raw_df.loc[0, "age"] = np.nan

    X = prepare_inference_data(
        raw_df,
        feature_store
    )

    assert pd.isna(X.iloc[0]["age"])
def test_missing_columns(raw_df, feature_store):

    raw_df = raw_df.drop(columns=["win_odds"])

    with pytest.raises(KeyError):

        prepare_inference_data(
            raw_df,
            feature_store
        )

def test_row_order(raw_df, feature_store):

    raw_df = raw_df.iloc[::-1].copy()

    X = prepare_inference_data(
        raw_df,
        feature_store
    )

    assert len(X) == len(raw_df)

    assert X["age"].tolist() == [5, 4]

    assert X["jockey_prev_races"].tolist() == [20, 10]
def test_input_not_modified(raw_df, feature_store):

    original_df = raw_df.copy(deep=True)

    prepare_inference_data(
        raw_df,
        feature_store
    )

    pd.testing.assert_frame_equal(
        raw_df,
        original_df
    )