"""CLI evaluation entry point.

Loads a saved model checkpoint and evaluates it against a labelled dataset,
printing a full metrics report and saving results to JSON.

Usage
-----
python scripts/evaluate.py \\
    --model models/saved/xgboost_final.pkl \\
    --data data/raw/telemetry.parquet \\
    --failures data/raw/failure_events.csv \\
    [--threshold 0.5] [--output reports/eval_results.json]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved failure prediction model")
    parser.add_argument("--model",    required=True, help="Path to model checkpoint (.pkl or .pt)")
    parser.add_argument("--data",     required=True, help="Telemetry CSV or Parquet path")
    parser.add_argument("--failures", required=True, help="Failure timestamps CSV path")
    parser.add_argument("--config",   default="configs/training.yaml")
    parser.add_argument("--features", default="configs/features.yaml")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--output",   default="reports/eval_results.json")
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
    from src.evaluation.metrics import compute_classification_metrics, generate_report

    loader = TelemetryLoader()
    df, labels = loader.load_with_labels(
        args.data, args.failures,
        lead_time_days=config.get("data", {}).get("failure_lead_time_days", 240),
    )

    prep = TelemetryPreprocessor()
    df_clean = prep.fit_transform(df, sensor_cols=sensor_cols)

    roll = RollingFeatureExtractor()
    cp = ChangepointFeatureExtractor()
    X_roll = roll.extract(df_clean, columns=sensor_cols)
    X_cp = cp.extract(df_clean, columns=sensor_cols)
    import pandas as pd
    X = pd.concat([X_roll, X_cp], axis=1).fillna(method="ffill").fillna(0.0)
    y = labels.reindex(X.index).fillna(0).values

    model_path = Path(args.model)
    if model_path.suffix == ".pkl":
        from src.models.xgboost_model import FailureXGBoost
        model = FailureXGBoost.load(str(model_path))
        proba = model.predict_proba(X)
        model_name = "XGBoost"
    else:
        logger.error(f"Unsupported model format: {model_path.suffix}")
        sys.exit(1)

    preds = (proba >= args.threshold).astype(int)
    metrics = compute_classification_metrics(y, preds, proba)
    report = generate_report(y, preds, proba, model_name=model_name)

    print(report)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"model": str(model_path), "threshold": args.threshold, **metrics}, f, indent=2)
    logger.info(f"Evaluation results saved to {args.output}")


if __name__ == "__main__":
    main()
