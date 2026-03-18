# Retail Demand Forecasting AI Pipeline

End-to-end ML engineering pipeline predicting Walmart item-level demand across 28 days using the M5 Forecasting dataset. Built with Python, TensorFlow, Google Cloud Platform, and LLM-powered analytics summaries.

## Architecture
```
M5 Kaggle CSVs → GCS Data Lake → Preprocessing Pipeline → Feature Engineering
→ LSTM Training (Local / Vertex AI) → Batch Inference → BigQuery → LLM Summary (Groq)
```

## Dashboard Outputs

### 28-Day Forecast vs Actual
![Forecast Dashboard](assets/forecast_dashboard.png)

### Average Forecast vs Actual — consistent demand items
![Average Forecast](assets/avg_forecast.png)

## Results

| Metric | Value |
|--------|-------|
| Val MAE (normalised) | 0.3234 |
| Forecast accuracy within 1 unit | 99.7% |
| Sequences forecasted | 448,200 |
| Forecast horizon | 28 days |
| Training epochs | 50 |
| Model parameters | 132,540 |

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Modelling | TensorFlow 2.x, stacked LSTM |
| Feature Engineering | Lag features, rolling stats, YoY signals, calendar encoding |
| Pipeline Orchestration | Config-driven YAML pipelines |
| Cloud Storage | Google Cloud Storage |
| Analytics | BigQuery |
| Cloud Training | Vertex AI custom training jobs |
| Containerisation | Docker, Google Container Registry |
| GenAI Summary | Groq API (Llama 3.3 70B) |
| Experiment Tracking | Local JSON artifacts |

## Project Structure
```
retail_demand_forecast/
├── configs/
│   ├── config.yaml              # Local config — single source of truth
│   └── config.gcp.yaml          # GCP path overrides
├── src/
│   ├── data/
│   │   ├── preprocessor.py      # Raw CSV → processed parquet
│   │   └── dataset_builder.py   # Features → LSTM sequences with normalisation
│   ├── features/
│   │   └── feature_engineer.py  # Lag, rolling, trend, YoY, calendar, price features
│   ├── models/
│   │   └── lstm_model.py        # Configurable stacked LSTM architecture
│   ├── training/
│   │   └── trainer.py           # Training loop, callbacks, experiment tracking
│   └── inference/
│       ├── predictor.py         # Batch inference pipeline
│       ├── bigquery_writer.py   # Write predictions to BigQuery
│       └── llm_summary.py       # Groq LLM demand planning narrative
├── dashboard/
│   ├── generate_outputs.py      # Forecast visualisations
│   └── data/                    # Generated charts and summary CSVs
├── scripts/
│   └── vertex_train.py          # Submit Vertex AI training job
├── docker/
│   └── Dockerfile               # Container definition
├── assets/
│   ├── forecast_dashboard.png   # Portfolio chart — forecast vs actual
│   └── avg_forecast.png         # Portfolio chart — average forecast
└── experiments/
    └── artifacts/               # JSON experiment logs with full training history
```

## Feature Engineering

| Feature Group | Features |
|--------------|---------|
| Lag features | sales_lag_7, sales_lag_14, sales_lag_28, sales_lag_56, sales_lag_364 |
| Rolling stats | roll_mean_7, roll_std_7, roll_mean_28, roll_std_28 |
| Trend | sales_trend_28 (28-day slope), yoy_ratio (year-over-year) |
| Calendar | dow_sin/cos, month_sin/cos, is_weekend, has_event, SNAP flags |
| Price | sell_price, price_lag_1w, price_pct_change, price_vs_store_mean |
| Categorical | item_id, dept_id, cat_id, store_id, state_id (label encoded) |

## Model Architecture
```
Input (28 timesteps × 30 features)
    ↓
LSTM Layer 1 (128 units, return_sequences=True)
    ↓
BatchNormalization
    ↓
LSTM Layer 2 (64 units)
    ↓
BatchNormalization
    ↓
Dense (32 units, ReLU)
    ↓
Dropout (0.2)
    ↓
Output (28 units, ReLU) — one per forecast day
```

## Quick Start

### Local
```bash
git clone <your-repo-url>
cd retail_demand_forecast
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Download M5 data
kaggle competitions download -c m5-forecasting-accuracy
unzip m5-forecasting-accuracy.zip -d data/raw/

# Run full pipeline
python -m src.data.preprocessor
python -m src.features.feature_engineer
python -m src.data.dataset_builder
python -m src.training.trainer
python -m src.inference.predictor
python -m src.inference.llm_summary
python -m dashboard.generate_outputs
```

### Docker
```bash
docker build -f docker/Dockerfile -t retail-demand-forecast .
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/experiments:/app/experiments \
  retail-demand-forecast
```

### GCP / Vertex AI
```bash
# Push image to GCR
docker push gcr.io/retail-demand-forecast-490603/retail-demand-forecast:latest

# Submit training job to Vertex AI
python scripts/vertex_train.py

# Query predictions in BigQuery
bq query --use_legacy_sql=false \
'SELECT
  ROUND(AVG(mae), 4) as mean_mae,
  COUNTIF(mae < 1) as within_1_unit,
  COUNT(*) as total_rows
FROM `retail-demand-forecast-490603.demand_forecasting.predictions`'
```

### LLM Demand Planning Summary
```bash
export GROQ_API_KEY="your_key_here"
python -m src.inference.llm_summary
```

Sample output:
```
The recent AI forecasting model run covered 448,200 item-store sequences
with a Mean Absolute Error of 0.3269 normalised units and 99.7% forecast
accuracy within 1 unit. Overall demand is trending down 1.1% over the
28-day horizon. 44,820 sequences are flagged as high-risk and require
manual review before the next replenishment cycle...
```

## Experiment Tracking

Every training run saves a JSON artifact to `experiments/artifacts/` containing:
- Run ID and timestamp
- Full model config (hidden units, dropout, learning rate, batch size)
- Per-epoch loss and MAE history
- Best val loss and MAE
- Model checkpoint path

## Key Design Decisions

**Config-driven pipeline** — every parameter lives in `config.yaml`. Switching from local to GCP requires only pointing to `config.gcp.yaml`. No code changes needed.

**Per-item normalisation** — sales are divided by each item's mean before training. This lets the model learn relative demand patterns across items with very different volumes — a critical step for retail forecasting.

**Stacked LSTM** — two LSTM layers capture both short-term patterns (weekly cycles, promotions) and longer-term trends (seasonality, year-over-year growth).

**Longer lags** — including 56-day and 364-day lags gives the model visibility into monthly patterns and same-week-last-year signals, significantly improving forecast stability.

**Intermittent demand** — many retail items have sparse, zero-heavy sales. The model performs well on consistent demand items (MAE ~0.30) but struggles with highly intermittent items — a known challenge in retail forecasting that typically requires separate model treatment.

## Cloud Architecture
```
Local Development
      ↓
Docker Container (python:3.11-slim + dependencies)
      ↓
Google Container Registry (gcr.io)
      ↓
Vertex AI Custom Training Job (n1-standard-4)
      ↓
Model artifacts → GCS bucket
      ↓
Batch predictions → BigQuery (demand_forecasting.predictions)
      ↓
LLM Summary → Groq API → demand planning narrative
```

## Upgrade Path

- [x] Local pipeline
- [x] Docker containerisation
- [x] GCS data lake
- [x] BigQuery predictions
- [x] Vertex AI training
- [ ] Vertex AI Pipelines (orchestration)
- [ ] Model serving endpoint
- [ ] Looker / Data Studio dashboard
- [ ] Automated retraining trigger

## Dataset

[M5 Forecasting — Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Kaggle)
Walmart item-level daily unit sales across 10 stores, 3 US states, ~5 years of history.
30,490 unique item-store combinations, 1,941 days of sales data.
