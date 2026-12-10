
import os
import pandas as pd
import requests
import json
import streamlit as st
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))
from src.config import BASE_NUMERIC_FEATURES

API_URL = os.getenv(
    "API_URL",
    "https://horse-racing-mlops.onrender.com"
).rstrip("/")

ID_COLUMNS = [
    "race_id",
    "horse_id",
    "jockey_id",
    "trainer_id"
]

REQUIRED_COLUMNS = ID_COLUMNS + BASE_NUMERIC_FEATURES

st.set_page_config(
    page_title="Horse Racing Predictor",
    page_icon="🏇",
)

st.title("🏇 Horse Racing Predictor")
st.write("Upload a CSV containing runners from one race.")

race_id = st.text_input("Race ID", value="race_001")

uploaded_file = st.file_uploader(
    "Upload race CSV",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, dtype={col: str for col in ID_COLUMNS})

    st.subheader("Uploaded data")
    st.dataframe(df)

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        st.error(f"Missing columns: {sorted(missing)}")
        st.stop()

    if df[ID_COLUMNS].isna().any().any():
        st.error("Race and entity IDs must not be missing.")
        st.stop()

    st.write(f"Number of races: {df['race_id'].nunique()}")
    st.write(f"Number of runners: {len(df)}")

    if st.button("Predict"):

        all_predictions = []

        try:

            with st.spinner("Generating predictions..."):

                for race_id, race_df in df.groupby("race_id"):

                    runners = race_df[
                        REQUIRED_COLUMNS[1:]
                    ]

                    payload = {
                        "race_id": race_id,
                        "runners": json.loads(
                            runners.to_json(orient="records")
                        )
                    }

                    response = requests.post(
                        f"{API_URL}/predict",
                        json=payload,
                        timeout=120
                    )

                    response.raise_for_status()

                    result = response.json()

                    predictions = pd.DataFrame(
                        result["predictions"]
                    )

                    predictions["race_id"] = race_id

                    all_predictions.append(predictions)

            st.session_state["predictions"] = pd.concat(
                all_predictions,
                ignore_index=True
            )

        except requests.RequestException as exc:

            st.session_state.pop("predictions", None)
            st.error(f"Prediction request failed: {exc}")

    if "predictions" in st.session_state:

        predictions = st.session_state["predictions"]

        st.subheader("Win probabilities")

        st.dataframe(predictions)

        selected_race = st.selectbox(
            "Select a race",
            predictions["race_id"].unique()
        )

        race_predictions = predictions[
            predictions["race_id"] == selected_race
        ]

        st.bar_chart(
            race_predictions.set_index("horse_id")[
                "win_probability"
            ]
        )

        st.download_button(
            label="Download predictions",
            data=predictions.to_csv(index=False),
            file_name="predictions.csv",
            mime="text/csv"
        )

else:

    st.session_state.pop("predictions", None)
