"""CLI entry point for training the engine failure prediction pipeline.

Usage
-----
python scripts/train.py \\
    --config configs/training.yaml \\
    --features configs/features.yaml \\
    --data data/raw/telemetry.parquet \\
    --failures data/raw/failure_events.csv \\
    [--hpo] [--hpo-trials 100] \\
    [--no-xgb] [--no-lstm] \\
    [--output models/saved]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train engine failure predictors")
    parser.add_argument("--config",   required=True, help="Path to training.yaml")
    parser.add_argument("--features", default="configs/features.yaml", help="Path to features.yaml")
    parser.add_argument("--data",     required=True, help="Telemetry CSV or Parquet path")
    parser.add_argument("--failures", required=True, help="Failure timestamps CSV path")
    parser.add_argument("--output",   default="models/saved", help="Checkpoint output directory")
    parser.add_argument("--hpo",      action="store_true", help="Run hyperparameter optimisation first")
    parser.add_argument("--hpo-trials", type=int, default=100, help="Number of Optuna trials")
    parser.add_argument("--no-xgb",   action="store_true", help="Skip XGBoost training")
    parser.add_argument("--no-lstm",  action="store_true", help="Skip LSTM training")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def setup_logging(level: str, log_dir: str = "logs") -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s  %(name)-30s  %(levelname)s  %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(f"{log_dir}/training.log"),
        ],
    )


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if Path(args.features).exists():
        with open(args.features) as f:
            feat_config = yaml.safe_load(f)
        config["features"] = feat_config

    sensor_cols = config.get("features", {}).get("sensor_columns")

    if args.hpo:
        logger.info("Starting hyperparameter optimisation...")
        from src.data.loader import TelemetryLoader
        from src.data.preprocessor import TelemetryPreprocessor
        from src.features.rolling_stats import RollingFeatureExtractor
        from src.training.hpo import HyperparameterOptimizer

        loader = TelemetryLoader()
        df, labels = loader.load_with_labels(
            args.data, args.failures,
            lead_time_days=config.get("data", {}).get("failure_lead_time_days", 240),
        )
        prep = TelemetryPreprocessor()
        df_clean = prep.fit_transform(df, sensor_cols=sensor_cols)

        roll = RollingFeatureExtractor()
        X = roll.extract(df_clean, columns=sensor_cols)
        X = X.fillna(method="ffill").fillna(0.0)
        y = labels.reindex(X.index).fillna(0).values

        hpo = HyperparameterOptimizer(
            n_trials=args.hpo_trials,
            study_dir=str(Path(args.output) / "optuna"),
        )
        if not args.no_xgb:
            best_xgb = hpo.optimize_xgboost(X, y)
            config["xgboost"].update(best_xgb)
            logger.info(f"XGBoost best params: {best_xgb}")
        if not args.no_lstm:
            best_lstm = hpo.optimize_lstm(X.values, y)
            config["lstm"].update(best_lstm)
            logger.info(f"LSTM best params: {best_lstm}")

    from src.training.trainer import TrainingPipeline

    pipeline = TrainingPipeline(
        config=config,
        checkpoint_dir=args.output,
        sensor_cols=sensor_cols,
        train_xgb=not args.no_xgb,
        train_lstm=not args.no_lstm,
    )
    results = pipeline.run(args.data, args.failures)

    metrics = results.get("metrics", {})
    logger.info("Training complete. Test metrics:")
    for model_name, m in metrics.items():
        logger.info(f"  {model_name}: {m}")

    metrics_out = Path(args.output) / "test_metrics.json"
    with open(metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_out}")


if __name__ == "__main__":
    main()
