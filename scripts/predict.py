"""Batch prediction script for unlabelled telemetry.

Loads a saved model and writes a CSV with predicted failure probabilities
and binary flags for each timestep in the input file.

Usage
-----
python scripts/predict.py \\
    --model models/saved/xgboost_final.pkl \\
    --data data/raw/new_batch.parquet \\
    --output predictions.csv \\
    [--threshold 0.5] [--ensemble models/saved/ensemble.pkl]
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch failure probability prediction")
    parser.add_argument("--model",    required=True, help="XGBoost checkpoint (.pkl)")
    parser.add_argument("--data",     required=True, help="Telemetry CSV or Parquet")
    parser.add_argument("--output",   default="predictions.csv")
    parser.add_argument("--config",   default="configs/training.yaml")
    parser.add_argument("--features", default="configs/features.yaml")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if Path(args.features).exists():
        with open(args.features) as f:
            config["features"] = yaml.safe_load(f)

    sensor_cols = config.get("features", {}).get("sensor_columns")

    from src.data.loader import TelemetryLoader
    from src.data.preprocessor import TelemetryPreprocessor
    from src.features.rolling_stats import RollingFeatureExtractor
    from src.features.changepoint import ChangepointFeatureExtractor
    from src.models.xgboost_model import FailureXGBoost

    loader = TelemetryLoader()
    df = loader.load(args.data)

    prep = TelemetryPreprocessor()
    df_clean = prep.fit_transform(df, sensor_cols=sensor_cols)

    roll = RollingFeatureExtractor()
    cp = ChangepointFeatureExtractor()
    X_roll = roll.extract(df_clean, columns=sensor_cols)
    X_cp = cp.extract(df_clean, columns=sensor_cols)
    X = pd.concat([X_roll, X_cp], axis=1).fillna(method="ffill").fillna(0.0)

    model = FailureXGBoost.load(args.model)
    proba = model.predict_proba(X)
    flags = (proba >= args.threshold).astype(int)

    output = pd.DataFrame(
        {"timestamp": X.index, "failure_probability": proba, "failure_flag": flags}
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    logger.info(
        f"Predictions written to {args.output}: "
        f"{flags.sum()} positive flags out of {len(flags)} rows"
    )


if __name__ == "__main__":
    main()
