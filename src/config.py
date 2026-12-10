# src/config.py
import pandas as pd
TARGET = "win_flag"

ENTITIES = {
    "jockey_id": "jockey",
    "trainer_id": "trainer"
}

VAL_CUTOFF_DATE = pd.Timestamp("2023-08-01")

BASE_NUMERIC_FEATURES = [
    "added_money",
    "age",
    "distance_yards",
    "num_places",
    "num_runners",
    "overweight",
    "place_odds",
    "stall",
    "weight_pounds",
    "win_odds",
]

HISTORICAL_FEATURES = [
    "jockey_prev_races",
    "jockey_prev_wins",
    "jockey_win_rate",
    "trainer_prev_races",
    "trainer_prev_wins",
    "trainer_win_rate",
]