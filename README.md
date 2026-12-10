# Horse Racing Win-Probability Modelling & MLOps

A deployed probabilistic inference system for time-dependent tabular race data. The system combines offline model training, historical feature aggregation and a REST inference service with an independently deployed web client.

**[Live application](https://horse-racing-mlops-kpqkhptts6drj4shxzwp9a.streamlit.app/)** · [OpenAPI documentation](https://horse-racing-mlops.onrender.com/docs)

## Application contract

The application estimates the probability of each horse winning a race, conditional on supplied pre-race information and persisted historical statistics. It accepts one or more complete races in a CSV file, with one row per runner. It does not retrieve live race cards or odds.

### Input schema

All 14 columns below are required. Identifiers are strings and must not be missing. Numeric fields must be numeric or blank where missing values are supported by the fitted imputer. Use consistent units and decimal odds matching the training dataset.

| Column | Type | Semantics |
|---|---|---|
| `race_id` | string | Race grouping key |
| `horse_id` | string | Horse identifier within a race |
| `jockey_id` | string | Historical jockey lookup key |
| `trainer_id` | string | Historical trainer lookup key |
| `added_money` | float | Added prize money, in training-data currency units |
| `age` | numeric | Horse age in years |
| `distance_yards` | numeric | Race distance in yards |
| `num_places` | integer | Number of paying places |
| `num_runners` | integer | Number of runners in the race |
| `overweight` | numeric | Weight above assigned weight, using training-data units |
| `place_odds` | float | Decimal place odds |
| `stall` | integer | Starting stall number |
| `weight_pounds` | numeric | Carried weight in pounds |
| `win_odds` | float | Decimal win odds |

The identifiers are not numerical model features. The backend derives six additional features from the jockey and trainer IDs. Neither historical counts nor the outcome label `win_flag` is required in the uploaded file.

### Example input

[Download synthetic example CSV](docs/examples/example_race.csv). The following fictional two-runner race illustrates the input contract; identifiers are illustrative and may not match the historical snapshot.

```csv
race_id,horse_id,jockey_id,trainer_id,added_money,age,distance_yards,num_places,num_runners,overweight,place_odds,stall,weight_pounds,win_odds
DEMO001,H001,J001,T001,5000,4,1320,1,2,0,1.8,1,126,1.8
DEMO001,H002,J002,T002,5000,5,1320,1,2,0,2.2,2,128,2.2
```

### Application usage

1. Open the live application and upload a CSV conforming to the schema above.
2. Include all runners in each race, with at least two runners per race and consistent race-level fields. Use unique horse IDs within each race.
3. Select **Predict**. The client groups rows by `race_id` and submits one request per race to the backend.
4. Inspect the prediction table, select a race to visualise its probability distribution, and export the predictions as CSV.

### Output schema

| Field | Type | Meaning |
|---|---|---|
| `race_id` | string | Input race identifier |
| `horse_id` | string | Input horse identifier |
| `win_probability` | float | Normalised estimated probability of winning, between 0 and 1 |

Probabilities sum to one within each submitted race (subject to floating-point rounding). For example, a value of 0.2111 represents an estimated 21.11% chance of winning, not a guaranteed outcome. Incomplete race fields distort the normalisation. The application is a modelling demonstration, not evidence of profitable betting performance.

![Prediction interface](docs/images/prediction-demo.png)

## System architecture


```mermaid
flowchart TD
    subgraph Offline[Offline training]
        A[Historical race CSV] --> B[Shared cleaning and preprocessing]
        B --> C[Chronological historical features]
        C --> D[Training and validation]
        D --> E[(Joblib model)]
        B --> F[Historical statistics snapshot]
        F --> G[(Parquet feature store)]
    end
    subgraph Online[Online inference]
        H[Raw CSV upload] --> I[Streamlit Cloud]
        I -->|POST /predict per race| J[FastAPI on Render]
        J --> K[Inference preprocessing]
        G --> K
        K --> L[Model prediction]
        E --> L
        L --> M[Race-level normalisation]
        M -->|JSON response| I
        I --> N[Table, chart and CSV export]
    end
    subgraph CI[Continuous integration]
        O[GitHub push or pull request] --> P[Pytest]
        P --> Q[Docker build]
    end
```

## Data and model architecture

### Offline training

Historical labelled race records are cleaned and ordered chronologically. Outcome-derived features must exclude the entire race being predicted. A chronological train-validation split is used instead of random sampling. The fitted model pipeline is serialised with Joblib; historical entity counts are persisted separately as Parquet artefacts.

### Training-serving feature contract

The model receives an ordered vector of 16 numerical features: the ten numerical input columns in the application schema followed by:

```text
jockey_prev_races, jockey_prev_wins, jockey_win_rate,
trainer_prev_races, trainer_prev_wins, trainer_win_rate
```

Shared feature configuration and preprocessing transformations reduce training-serving skew. During training, historical counts are calculated from preceding observations; during serving, counts are retrieved from a fixed historical snapshot. Counts represent runner starts, not necessarily distinct races. Win rates are derived as wins divided by starts; unseen entities use zero counts and the stored global win-rate prior. The snapshot must precede the races being predicted; the service does not enforce a point-in-time cutoff for arbitrary uploads.

### Artefact lifecycle

| Artefact | Responsibility |
|---|---|
| `models/model.joblib` | Fitted scikit-learn inference pipeline, including preprocessing fitted during training |
| `data/features/jockey.parquet` | Jockey lookup keys and historical counts |
| `data/features/trainer.parquet` | Trainer lookup keys and historical counts |
| `data/features/metadata.parquet` | Global win-rate prior |

Model and feature artefacts are loaded at backend startup and reused across requests. They are deployed with the backend image; refreshing historical statistics requires regenerating the snapshot and redeploying or explicitly updating the service. There is no live database or automated feature refresh.

### Inference execution

FastAPI validates the request with Pydantic and converts runner records into a DataFrame. The inference module constructs the ordered feature matrix, invokes the fitted pipeline's `predict_proba`, and normalises positive-class probabilities within each race:

```text
p_i = q_i / sum(q_j for j in the same race)
```

Here `q_i` is the independent binary classifier probability. Normalisation enforces the single-winner constraint but does not establish calibration. The deployed scikit-learn pipeline is distinct from the exploratory XGBoost models in the benchmark below.
