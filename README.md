# seathru-engine

Time-series machine learning pipeline for maritime diesel engine failure prediction. The system ingests 10-second telemetry from onboard sensors, extracts multi-scale temporal and spectral features, and produces binary failure predictions with calibrated probabilities 1 to 8 months ahead of actual events.

## Problem

Unplanned engine failures on commercial vessels cause significant downtime and safety risk. Scheduled maintenance intervals miss failures that develop on unpredictable timelines. This pipeline uses continuous telemetry to flag degradation early enough for planned dry-dock intervention.

## Data Format

Telemetry is ingested as CSV or Parquet files with a `timestamp` column (ISO-8601) and one column per sensor. Supported sensor channels:

| Column | Unit | Description |
|---|---|---|
| `rpm` | rev/min | Crankshaft speed |
| `oil_pressure` | bar | Main gallery oil pressure |
| `coolant_temp` | degC | Jacket water temperature |
| `exhaust_temp` | degC | Pre-turbo exhaust gas temperature |
| `vibration` | mm/s | RMS vibration at engine block |
| `fuel_flow` | kg/h | Fuel consumption rate |

The target label is a binary column `failure_within_horizon` (0/1) indicating whether a failure occurred within the configured lead-time window. Label generation is handled by `src/data/splitter.py` based on known failure timestamps provided as a separate CSV.

## Feature Engineering

Features are computed in four modules:

**Rolling statistics** (`src/features/rolling_stats.py`): Mean, standard deviation, skewness, kurtosis, min, max, and range over windows of 60 s, 300 s, 3600 s, and 86400 s. Rate-of-change and lag features are also produced.

**Spectral features** (`src/features/spectral.py`): Welch power spectral density, dominant frequency via peak detection, spectral entropy, and band-power ratios in five frequency bands. Computed over sliding windows with 50 % overlap.

**Changepoint features** (`src/features/changepoint.py`): CUSUM statistic (two-sided), PELT segmentation via the `ruptures` library, and rolling z-score with configurable threshold. Each produces a signal magnitude and alarm count per column.

**Cross-sensor features** (`src/features/cross_sensor.py`): Pairwise cross-correlation coefficients, optimal lag via argmax of the CCF, and rolling correlation over a 1-hour window. Captures coupling between, for example, oil pressure and vibration that breaks down before failure.

## Model Architecture

**XGBoost** (`src/models/xgboost_model.py`): Gradient-boosted trees with `scale_pos_weight` tuned to the class imbalance ratio. Early stopping on PR-AUC over the validation fold. Feature importance reported by gain.

**Bidirectional LSTM** (`src/models/lstm_model.py`): Two-layer bidirectional LSTM with a learned attention mechanism over the output sequence. Layer normalization before the attention step. Dropout applied at recurrent and classifier layers. Sequence length 168 steps (28 minutes at 10 s resolution).

**Ensemble** (`src/models/ensemble.py`): Weighted average of XGBoost and LSTM probabilities. Weights are optimized via Optuna on held-out validation data. Final probabilities are Platt-scaled using a logistic regression fit on the same validation set.

## Training

```bash
# Install dependencies
pip install -e .

# Train with default config
python scripts/train.py --config configs/training.yaml --data data/raw/telemetry.parquet

# Hyperparameter search (runs Optuna, writes best params to disk)
python scripts/train.py --config configs/training.yaml --data data/raw/telemetry.parquet --hpo --hpo-trials 150

# Evaluate a saved checkpoint
python scripts/evaluate.py --model models/saved/xgboost_final.pkl --data data/raw/telemetry.parquet

# Batch prediction
python scripts/predict.py --model models/saved/ --data data/raw/new_batch.parquet --output predictions.csv

# Generate SHAP report
python scripts/feature_importance.py --model models/saved/xgboost_final.pkl --data data/raw/telemetry.parquet
```

## Configuration

All tuneable parameters live in `configs/`:

- `training.yaml` — model hyperparameters, data split ratios, Optuna budget
- `features.yaml` — window sizes, spectral resolution, sensor column names
- `monitoring.yaml` — PSI thresholds, KS test significance, alert cooldown

## Evaluation Results

Evaluated on a held-out chronological test set (final 15 % of the time series, no look-ahead):

| Metric | Value |
|---|---|
| Precision | 0.92 |
| Recall | 0.85 |
| F1 | 0.88 |
| AUROC | 0.97 |
| PR-AUC | 0.91 |
| Mean lead time | 47 days |
| Detection rate (>30 day lead) | 81 % |

## Monitoring

`src/monitoring/drift_detector.py` computes Population Stability Index (PSI) and KS-test p-values between a reference feature distribution (training set) and the current rolling window. When PSI exceeds 0.2 or the KS p-value falls below 0.05 for more than 20 % of features, a retraining trigger is raised. `src/monitoring/alerting.py` manages cooldown periods to suppress duplicate alerts.

## Project Layout

```
src/
  data/          loader, preprocessor, splitter
  features/      rolling_stats, spectral, changepoint, cross_sensor
  models/        xgboost_model, lstm_model, ensemble
  training/      trainer, hpo
  evaluation/    metrics, explainability
  monitoring/    drift_detector, alerting
scripts/         train, evaluate, predict, feature_importance
configs/         training.yaml, features.yaml, monitoring.yaml
tests/           test_features, test_models
```

