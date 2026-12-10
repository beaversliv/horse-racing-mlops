import pandas as pd
from pathlib import Path
from src.config import ENTITIES, TARGET

def build_feature_store(df):
    feature_store = {}
    for entity_id, entity_name in ENTITIES.items():
        stats = (df.groupby(entity_id, sort=False)["win_flag"].agg(["count", "sum"]).reset_index())

        stats = stats.rename(columns={
            "count": f"{entity_name}_prev_races",
            "sum": f"{entity_name}_prev_wins"
        })
        stats[f"{entity_name}_win_rate"] = stats[f"{entity_name}_prev_wins"] / stats[f"{entity_name}_prev_races"]
        feature_store[entity_name] = stats
        feature_store["global_win_rate"] = df["win_flag"].mean()
    return feature_store

def save_feature_store(feature_store, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for prefix in ENTITIES.values():

        feature_store[prefix].to_parquet(
            output_dir / f"{prefix}.parquet",
            index=False
        )

    metadata = pd.DataFrame({
        "global_win_rate": [feature_store["global_win_rate"]]
    })

    metadata.to_parquet(
        output_dir / "metadata.parquet",
        index=False
    )
    print(f"Feature store saved to {output_dir}")

def load_feature_store(input_dir):
    input_dir = Path(input_dir)
    feature_store = {}
    for prefix in ENTITIES.values():
        feature_store[prefix] = pd.read_parquet(input_dir / f"{prefix}.parquet")

    metadata = pd.read_parquet(input_dir / "metadata.parquet")
    feature_store["global_win_rate"] = metadata["global_win_rate"].iloc[0]

    return feature_store