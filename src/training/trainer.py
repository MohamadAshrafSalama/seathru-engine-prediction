"""Unified training pipeline: data loading through model checkpointing.

Orchestrates the full sequence:
  1. Load raw telemetry and failure labels
  2. Preprocess (cleaning, normalisation)
  3. Extract features (rolling, spectral, changepoint, cross-sensor)
  4. Temporal split into train / val / test
  5. Train XGBoost and/or LSTM
  6. Build and calibrate ensemble
  7. Evaluate on test set and save artefacts
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.loader import TelemetryLoader
from src.data.preprocessor import TelemetryPreprocessor
from src.data.splitter import TemporalSplitter
from src.features.changepoint import ChangepointFeatureExtractor
from src.features.cross_sensor import CrossSensorFeatureExtractor
from src.features.rolling_stats import RollingFeatureExtractor
from src.features.spectral import SpectralFeatureExtractor
from src.models.ensemble import FailureEnsemble
from src.models.lstm_model import LSTMFailurePredictor
from src.models.xgboost_model import FailureXGBoost

logger = logging.getLogger(__name__)


class TrainingPipeline:
    """End-to-end engine failure prediction training pipeline.

    Parameters
    ----------
    config:
        Dictionary loaded from training.yaml and features.yaml.
    checkpoint_dir:
        Directory where model artefacts and metrics are saved.
    sensor_cols:
        Explicit list of sensor column names. If None, all numeric columns
        in the loaded data are used.
    train_xgb, train_lstm:
        Flags to enable/disable each model type.
    """

    def __init__(
        self,
        config: Dict,
        checkpoint_dir: str = "models/saved",
        sensor_cols: Optional[List[str]] = None,
        train_xgb: bool = True,
        train_lstm: bool = True,
    ):
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.sensor_cols = sensor_cols
        self.train_xgb = train_xgb
        self.train_lstm = train_lstm

        self._xgb_model: Optional[FailureXGBoost] = None
        self._lstm_model: Optional[LSTMFailurePredictor] = None
        self._ensemble: Optional[FailureEnsemble] = None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(
        self,
        telemetry_path: str,
        failure_csv: str,
    ) -> Dict:
        """Run the full training pipeline.

        Parameters
        ----------
        telemetry_path:
            Path to raw CSV or Parquet telemetry file.
        failure_csv:
            CSV file with 'failure_timestamp' column.

        Returns
        -------
        Dictionary with trained models, feature names, and test metrics.
        """
        t0 = time.time()
        logger.info("=== Training pipeline started ===")

        # --- Step 1: Load ---
        df, labels = self._load(telemetry_path, failure_csv)

        # --- Step 2: Preprocess ---
        df_clean = self._preprocess(df)

        # --- Step 3: Features ---
        X = self._build_features(df_clean)

        # Align labels after feature extraction (some features produce NaN rows)
        X, labels = self._align(X, labels)

        # --- Step 4: Split ---
        splitter = self._make_splitter()
        train, val, test = splitter.split(X, labels)
        logger.info(
            f"Split sizes: train={len(train.X):,} val={len(val.X):,} test={len(test.X):,}"
        )

        # --- Step 5: Train models ---
        results: Dict = {"models": {}, "metrics": {}}

        xgb_val_proba = lstm_val_proba = None

        if self.train_xgb:
            xgb_model, xgb_val_proba = self._train_xgb(train, val)
            results["models"]["xgboost"] = xgb_model
            self._xgb_model = xgb_model

        if self.train_lstm:
            lstm_model, lstm_val_proba = self._train_lstm(train, val)
            results["models"]["lstm"] = lstm_model
            self._lstm_model = lstm_model

        # --- Step 6: Ensemble ---
        if self.train_xgb and self.train_lstm and xgb_val_proba is not None and lstm_val_proba is not None:
            xgb_vp = xgb_val_proba[:min(len(xgb_val_proba), len(lstm_val_proba))]
            lstm_vp = lstm_val_proba[:min(len(xgb_val_proba), len(lstm_val_proba))]
            y_val_trimmed = val.y.values[:len(xgb_vp)]

            ensemble = FailureEnsemble(platt_scaling=True)
            ensemble.optimize_weights_optuna(xgb_vp, lstm_vp, y_val_trimmed)
            ensemble.fit_calibration(xgb_vp, lstm_vp, y_val_trimmed)
            target_prec = self.config.get("ensemble", {}).get("target_precision", 0.90)
            ensemble.optimize_threshold(xgb_vp, lstm_vp, y_val_trimmed, target_precision=target_prec)

            ensemble.save(str(self.checkpoint_dir / "ensemble.pkl"))
            results["models"]["ensemble"] = ensemble
            self._ensemble = ensemble

        # --- Step 7: Evaluate on test set ---
        test_metrics = self._evaluate_test(test, results["models"])
        results["metrics"] = test_metrics
        results["feature_names"] = X.columns.tolist()

        # Save metrics
        metrics_path = self.checkpoint_dir / "test_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(test_metrics, f, indent=2)

        elapsed = time.time() - t0
        logger.info(f"=== Training pipeline complete in {elapsed:.1f}s ===")
        logger.info(f"Test metrics: {test_metrics}")
        return results

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def _load(self, telemetry_path: str, failure_csv: str):
        data_cfg = self.config.get("data", {})
        loader = TelemetryLoader(timestamp_col=data_cfg.get("timestamp_col", "timestamp"))
        df, labels = loader.load_with_labels(
            telemetry_path,
            failure_csv,
            lead_time_days=data_cfg.get("failure_lead_time_days", 240),
        )
        return df, labels

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        prep_cfg = self.config.get("preprocessing", {})
        preprocessor = TelemetryPreprocessor(
            max_gap_seconds=prep_cfg.get("max_gap_seconds", 300),
            outlier_sigma=prep_cfg.get("outlier_sigma", 3.5),
            normalization=prep_cfg.get("normalization", "minmax"),
        )
        return preprocessor.fit_transform(df, sensor_cols=self.sensor_cols)

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        feat_cfg = self.config.get("features", {})
        cols = self.sensor_cols or df.select_dtypes(include=[np.number]).columns.tolist()

        parts = []

        # Rolling stats
        roll = RollingFeatureExtractor(
            windows=feat_cfg.get("rolling", {}).get("windows_seconds", [6, 30, 360, 8640]),
        )
        parts.append(roll.extract(df, columns=cols))
        logger.info(f"Rolling features: {parts[-1].shape[1]} columns")

        # Spectral
        spec = SpectralFeatureExtractor()
        spec_features = spec.extract(df, columns=cols)
        if len(spec_features) > 0:
            # Reindex spectral features to align with df
            spec_features = spec_features.reindex(df.index, method="nearest")
            parts.append(spec_features)
            logger.info(f"Spectral features: {spec_features.shape[1]} columns")

        # Changepoint
        cp = ChangepointFeatureExtractor()
        parts.append(cp.extract(df, columns=cols))
        logger.info(f"Changepoint features: {parts[-1].shape[1]} columns")

        # Cross-sensor
        xs = CrossSensorFeatureExtractor()
        xs_features = xs.extract(df, columns=cols)
        if len(xs_features.columns) > 0:
            parts.append(xs_features)
            logger.info(f"Cross-sensor features: {xs_features.shape[1]} columns")

        X = pd.concat(parts, axis=1)
        logger.info(f"Total feature matrix: {X.shape}")
        return X

    def _align(
        self, X: pd.DataFrame, labels: pd.Series
    ):
        """Drop rows with all-NaN features and align labels."""
        X = X.fillna(method="ffill").fillna(0.0)
        common_idx = X.index.intersection(labels.index)
        return X.loc[common_idx], labels.loc[common_idx]

    def _make_splitter(self) -> TemporalSplitter:
        data_cfg = self.config.get("data", {})
        return TemporalSplitter(
            train_frac=data_cfg.get("train_split", 0.70),
            val_frac=data_cfg.get("val_split", 0.15),
            test_frac=data_cfg.get("test_split", 0.15),
        )

    def _train_xgb(self, train, val):
        xgb_cfg = self.config.get("xgboost", {})
        model = FailureXGBoost(
            n_estimators=xgb_cfg.get("n_estimators", 900),
            max_depth=xgb_cfg.get("max_depth", 8),
            learning_rate=xgb_cfg.get("learning_rate", 0.018),
            subsample=xgb_cfg.get("subsample", 0.82),
            colsample_bytree=xgb_cfg.get("colsample_bytree", 0.65),
            early_stopping_rounds=xgb_cfg.get("early_stopping_rounds", 60),
        )
        logger.info("Training XGBoost...")
        model.fit(train.X, train.y.values, val.X, val.y.values)
        model.save(str(self.checkpoint_dir / "xgboost_final.pkl"))

        val_proba = model.predict_proba(val.X)
        return model, val_proba

    def _train_lstm(self, train, val):
        lstm_cfg = self.config.get("lstm", {})
        n_features = train.X.shape[1]
        model = LSTMFailurePredictor(
            input_size=n_features,
            hidden_size=lstm_cfg.get("hidden_size", 192),
            num_layers=lstm_cfg.get("num_layers", 2),
            dropout=lstm_cfg.get("dropout", 0.28),
            seq_length=lstm_cfg.get("sequence_length", 168),
            batch_size=lstm_cfg.get("batch_size", 64),
            learning_rate=lstm_cfg.get("learning_rate", 0.0008),
            max_epochs=lstm_cfg.get("max_epochs", 120),
            patience=lstm_cfg.get("patience", 18),
        )
        logger.info("Training LSTM...")
        model.fit(
            train.X.values, train.y.values,
            val.X.values, val.y.values,
        )
        model.save(str(self.checkpoint_dir / "lstm_final.pt"))

        val_proba = model.predict_proba(val.X.values)
        return model, val_proba

    def _evaluate_test(self, test, models: Dict) -> Dict:
        from sklearn.metrics import (
            precision_score, recall_score, f1_score,
            roc_auc_score, average_precision_score,
        )
        y_true = test.y.values
        metrics: Dict = {}

        for name, model in models.items():
            if name == "ensemble":
                continue
            try:
                if hasattr(model, "predict_proba"):
                    if name == "lstm":
                        proba = model.predict_proba(test.X.values)
                        seq_len = model.seq_length
                        y_eval = y_true[seq_len - 1:]
                        proba = proba[:len(y_eval)]
                    else:
                        proba = model.predict_proba(test.X)
                        y_eval = y_true
                    preds = (proba >= 0.5).astype(int)
                    metrics[name] = {
                        "precision": float(precision_score(y_eval, preds, zero_division=0)),
                        "recall": float(recall_score(y_eval, preds, zero_division=0)),
                        "f1": float(f1_score(y_eval, preds, zero_division=0)),
                        "auroc": float(roc_auc_score(y_eval, proba)),
                        "pr_auc": float(average_precision_score(y_eval, proba)),
                    }
            except Exception as exc:
                logger.warning(f"Could not evaluate {name}: {exc}")

        return metrics
