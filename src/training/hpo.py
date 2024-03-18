"""Hyperparameter optimisation for XGBoost and LSTM using Optuna.

Uses MedianPruner to terminate unpromising trials early. Searches over:
  - XGBoost: max_depth, learning_rate, n_estimators, subsample,
             colsample_bytree, min_child_weight, reg_alpha, reg_lambda
  - LSTM: hidden_size, num_layers, learning_rate, dropout, seq_length

Results are persisted in an Optuna RDB study and the best parameters
are written as JSON alongside the study database.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class HyperparameterOptimizer:
    """Optuna-based HPO for XGBoost and LSTM failure predictors.

    Parameters
    ----------
    n_trials:
        Maximum number of Optuna trials per model.
    timeout_hours:
        Wall-clock timeout per study.
    n_folds:
        Number of time-series CV folds for each trial evaluation.
    n_startup_trials:
        Trials before pruning is activated.
    seed:
        Random seed for the TPE sampler.
    study_dir:
        Directory for Optuna SQLite study storage and JSON outputs.
    """

    def __init__(
        self,
        n_trials: int = 150,
        timeout_hours: float = 10.0,
        n_folds: int = 3,
        n_startup_trials: int = 15,
        seed: int = 42,
        study_dir: str = "optuna_studies",
    ):
        self.n_trials = n_trials
        self.timeout = timeout_hours * 3600
        self.n_folds = n_folds
        self.n_startup_trials = n_startup_trials
        self.seed = seed
        self.study_dir = Path(study_dir)
        self.study_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # XGBoost HPO
    # ------------------------------------------------------------------

    def optimize_xgboost(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        metric: str = "pr_auc",
    ) -> Dict:
        """Run Optuna study for XGBoost hyperparameters.

        Parameters
        ----------
        metric:
            'f1' or 'pr_auc' — objective metric.

        Returns
        -------
        Best hyperparameter dictionary.
        """
        import optuna
        from sklearn.metrics import f1_score, average_precision_score
        from sklearn.model_selection import TimeSeriesSplit

        from src.models.xgboost_model import FailureXGBoost

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = f"sqlite:///{self.study_dir}/xgboost_study.db"

        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=self.n_startup_trials,
            n_warmup_steps=2,
        )
        study = optuna.create_study(
            study_name="xgboost_failure",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.seed),
            pruner=pruner,
            storage=storage,
            load_if_exists=True,
        )

        tscv = TimeSeriesSplit(n_splits=self.n_folds)

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.004, 0.12, log=True),
                "subsample": trial.suggest_float("subsample", 0.55, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.0, 0.5),
            }

            fold_scores = []
            for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X)):
                X_t, X_v = X.iloc[train_idx], X.iloc[val_idx]
                y_t, y_v = y[train_idx], y[val_idx]

                if y_t.sum() == 0 or y_v.sum() == 0:
                    continue

                model = FailureXGBoost(**params)
                model.fit(X_t, y_t, X_v, y_v, verbose=0)
                proba = model.predict_proba(X_v)

                if metric == "pr_auc":
                    score = float(average_precision_score(y_v, proba))
                else:
                    preds = (proba >= 0.5).astype(int)
                    score = float(f1_score(y_v, preds, zero_division=0))
                fold_scores.append(score)

                trial.report(np.mean(fold_scores), fold_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            return float(np.mean(fold_scores)) if fold_scores else 0.0

        study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )

        best = study.best_params
        logger.info(
            f"XGBoost HPO complete | best_{metric}={study.best_value:.4f} | "
            f"trials={len(study.trials)}"
        )
        self._save_best_params(best, "xgboost_best_params.json")
        return best

    # ------------------------------------------------------------------
    # LSTM HPO
    # ------------------------------------------------------------------

    def optimize_lstm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        metric: str = "pr_auc",
    ) -> Dict:
        """Run Optuna study for LSTM hyperparameters.

        Parameters
        ----------
        X:
            2-D numpy array of shape (n_timesteps, n_features).
        y:
            Binary label array.

        Returns
        -------
        Best hyperparameter dictionary.
        """
        import optuna
        from sklearn.metrics import f1_score, average_precision_score

        from src.models.lstm_model import LSTMFailurePredictor

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = f"sqlite:///{self.study_dir}/lstm_study.db"

        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=self.n_startup_trials,
            n_warmup_steps=3,
        )
        study = optuna.create_study(
            study_name="lstm_failure",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.seed),
            pruner=pruner,
            storage=storage,
            load_if_exists=True,
        )

        n_features = X.shape[1] if X.ndim > 1 else 1
        split = int(len(X) * 0.80)

        def objective(trial: optuna.Trial) -> float:
            hidden_size = trial.suggest_categorical("hidden_size", [64, 128, 192, 256])
            num_layers = trial.suggest_int("num_layers", 1, 3)
            dropout = trial.suggest_float("dropout", 0.10, 0.50)
            seq_length = trial.suggest_categorical("seq_length", [72, 120, 168, 240])
            batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
            lr = trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True)
            wd = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

            X_t, X_v = X[:split], X[split:]
            y_t, y_v = y[:split], y[split:]

            if y_t.sum() == 0 or y_v.sum() == 0:
                return 0.0

            model = LSTMFailurePredictor(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                seq_length=seq_length,
                batch_size=batch_size,
                learning_rate=lr,
                weight_decay=wd,
                max_epochs=25,
                patience=8,
            )
            model.fit(X_t, y_t, X_v, y_v)
            proba = model.predict_proba(X_v)

            # Align with sequence offset
            y_eval = y_v[seq_length - 1 :]
            proba = proba[: len(y_eval)]
            if len(y_eval) == 0 or y_eval.sum() == 0:
                return 0.0

            if metric == "pr_auc":
                score = float(average_precision_score(y_eval, proba))
            else:
                preds = (proba >= 0.5).astype(int)
                score = float(f1_score(y_eval, preds, zero_division=0))

            trial.report(score, 0)
            if trial.should_prune():
                raise optuna.TrialPruned()

            return score

        study.optimize(
            objective,
            n_trials=min(self.n_trials, 50),
            timeout=self.timeout,
            show_progress_bar=False,
        )

        best = study.best_params
        logger.info(
            f"LSTM HPO complete | best_{metric}={study.best_value:.4f} | "
            f"trials={len(study.trials)}"
        )
        self._save_best_params(best, "lstm_best_params.json")
        return best

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _save_best_params(self, params: Dict, filename: str) -> None:
        out = self.study_dir / filename
        with open(out, "w") as f:
            json.dump(params, f, indent=2)
        logger.info(f"Best params saved to {out}")

    def load_best_params(self, model: str = "xgboost") -> Optional[Dict]:
        fname = f"{model}_best_params.json"
        path = self.study_dir / fname
        if not path.exists():
            return None
        with open(path) as f:
            return json.load(f)
