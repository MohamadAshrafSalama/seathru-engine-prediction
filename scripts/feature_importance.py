"""Generate SHAP-based feature importance reports from a trained XGBoost model.

Produces summary plot, waterfall plot for the highest-risk sample, and a
ranked importance CSV.

Usage
-----
python scripts/feature_importance.py \\
    --model models/saved/xgboost_final.pkl \\
    --data data/raw/telemetry.parquet \\
    [--output reports/shap] [--top-n 30] [--max-samples 2000]
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SHAP feature importance report")
    parser.add_argument("--model",   required=True)
    parser.add_argument("--data",    required=True)
    parser.add_argument("--config",  default="configs/training.yaml")
    parser.add_argument("--features", default="configs/features.yaml")
    parser.add_argument("--output",  default="reports/shap")
    parser.add_argument("--top-n",   type=int, default=30)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger(__name__)

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if Path(args.features).exists():
        with open(args.features) as f:
            config["features"] = yaml.safe_load(f)

    sensor_cols = config.get("features", {}).get("sensor_columns")

    import pandas as pd
    from src.data.loader import TelemetryLoader
    from src.data.preprocessor import TelemetryPreprocessor
    from src.features.rolling_stats import RollingFeatureExtractor
    from src.models.xgboost_model import FailureXGBoost
    from src.evaluation.explainability import SHAPExplainer

    loader = TelemetryLoader()
    df = loader.load(args.data)
    prep = TelemetryPreprocessor()
    df_clean = prep.fit_transform(df, sensor_cols=sensor_cols)

    roll = RollingFeatureExtractor()
    X = roll.extract(df_clean, columns=sensor_cols).fillna(method="ffill").fillna(0.0)

    model = FailureXGBoost.load(args.model)

    explainer = SHAPExplainer(
        model=model,
        max_samples=args.max_samples,
        output_dir=args.output,
    )
    explainer.fit(X)
    importance = explainer.generate_full_report(top_n=args.top_n)

    out_csv = Path(args.output) / "feature_importance.csv"
    importance.to_csv(out_csv, index=False)
    logger.info(f"Feature importance table saved to {out_csv}")
    print(importance.head(args.top_n).to_string(index=False))


if __name__ == "__main__":
    main()
