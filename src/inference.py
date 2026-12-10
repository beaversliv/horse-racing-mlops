import pandas as pd
from pathlib import Path
from src.preprocessing import prepare_inference_data
from src.feature_store import load_feature_store
import joblib

def load_model(model_path):
    model = joblib.load(model_path)
    return model

def normalize_probabilities(df):
    race_sum = (
        df.groupby("race_id")["win_probability"].transform("sum")
    )
    df["win_probability"] = df["win_probability"] / race_sum
    return df

def predict(df,model,feature_store):

    x = prepare_inference_data(df, feature_store)

    probabilities = model.predict_proba(x)[:, 1]
    result_df = df[["race_id", "horse_id"]].copy()
    result_df["win_probability"] = probabilities
    result_df = normalize_probabilities(result_df)
    return result_df

def main():
    input_path = "data/raw/test.csv"
    model_path = "models/model.joblib"
    feature_store_path = "data/features"
    output_path = Path("data/predictions/predictions.csv")

    print("Loading raw data...")
    df = pd.read_csv(input_path)

    print("Loading model...")
    model = load_model(model_path)

    print("Loading feature store...")
    feature_store = load_feature_store(feature_store_path)

    print("Making predictions...")
    result = predict(df, model, feature_store)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

if __name__ == "__main__":
    main()