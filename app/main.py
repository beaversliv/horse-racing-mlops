from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from src.inference import predict, load_model
from src.feature_store import load_feature_store

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "model.joblib"

FEATURE_STORE_PATH = ROOT_DIR / "data" / "features"

model_store = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_store["pipeline"] = load_model(MODEL_PATH)
    model_store["feature_store"] = load_feature_store(FEATURE_STORE_PATH)
    yield
    model_store.clear()


app = FastAPI(
    title="Horse Racing Prediction API",
    version="2.0.0",
    lifespan=lifespan,
)


class Runner(BaseModel):

    model_config = ConfigDict(extra="forbid")

    horse_id: str
    jockey_id: str
    trainer_id: str

    added_money: float | None
    age: float | None
    distance_yards: float | None
    num_places: float | None
    num_runners: float | None
    overweight: float | None
    place_odds: float | None
    stall: float | None
    weight_pounds: float | None
    win_odds: float | None


class RaceRequest(BaseModel):

    race_id: str

    runners: list[Runner] = Field(min_length=2)


@app.get("/")
def home():
    return {"message": "Horse Racing API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_endpoint(request: RaceRequest):

    df = pd.DataFrame([
        runner.model_dump()
        for runner in request.runners
    ])

    df["race_id"] = request.race_id

    try:

        result = predict(
            df,
            model_store["pipeline"],
            model_store["feature_store"]
        )

    except (ValueError, TypeError) as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    return {
        "race_id": request.race_id,
        "predictions": result[
            ["horse_id", "win_probability"]
        ].to_dict(orient="records")
    }