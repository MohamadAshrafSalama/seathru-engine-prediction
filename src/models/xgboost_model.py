"""XGBoost classifier for engine failure prediction.

Wraps XGBClassifier with automatic class-weight computation, early stopping
on PR-AUC, feature importance extraction (gain, weight, cover), and
serialisation helpers.
"""

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

logger = logging.getLogger(__name__)


class FailureXGBoost:
    """XGBoost binary classifier for engine failure prediction.

    Parameters
    ----------
    n_estimators:
        Maximum number of boosting rounds.
    max_depth:
        Maximum tree depth.
    learning_rate:
        Step size shrinkage (eta).
    subsample:
        Row sampling fraction per tree.
    colsample_bytree:
        Column sampling fraction per tree.
    min_child_weight:
        Minimum sum of instance weight in a child leaf.
    reg_alpha, reg_lambda:
        L1 and L2 regularisation terms.
    gamma:
        Minimum loss reduction required to split a leaf.
    scale_pos_weight:
        Weight for positive class. If None, computed from training labels.
    early_stopping_rounds:
        Number of rounds without improvement before stopping.
    eval_metric:
        XGBoost evaluation metric for early stopping (e.g. 'aucpr').
    random_state:
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 900,
        max_depth: int = 8,
        learning_rate: float = 0.018,
        subsample: float = 0.82,
        colsample_bytree: float = 0.65,
        min_child_weight: int = 4,
        reg_alpha: float = 0.12,
        reg_lambda: float = 1.2,
        gamma: float = 0.05,
        scale_pos_weight: Optional[float] = None,
        early_stopping_rounds: int = 60,
        eval_metric: str = "aucpr",
        random_state: int = 42,
    ):
        self._init_params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            gamma=gamma,
            eval_metric=eval_metric,
            tree_method="hist",
            random_state=random_state,
        )
        self._scale_pos_weight = scale_pos_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names: List[str] = []
        self.best_iteration: int = 0
        self.best_score: float = 0.0

    # ------------------------------------------------------------------
    # Fit / predict
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: int = 50,
    ) -> "FailureXGBoost":
        """Train the XGBoost model.

        Parameters
        ----------
        X_train, y_train:
            Training features and binary labels.
        X_val, y_val:
            Optional validation set for early stopping and score tracking.
        verbose:
            Print training logs every N rounds (0 to suppress).
        """
        self.feature_names = X_train.columns.tolist()

        spw = self._scale_pos_weight
        if spw is None:
            spw = self._compute_spw(y_train)

        params = dict(self._init_params, scale_pos_weight=spw)
        self.model = xgb.XGBClassifier(**params)

        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))

        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            early_stopping_rounds=self.early_stopping_rounds if X_val is not None else None,
            verbose=verbose,
        )

        self.best_iteration = getattr(self.model, "best_iteration", self._init_params["n_estimators"])
        self.best_score = getattr(self.model, "best_score", 0.0)

        if X_val is not None and y_val is not None:
            val_proba = self.predict_proba(X_val)
            pr_auc = average_precision_score(y_val, val_proba)
            logger.info(
                f"Training complete | best_iteration={self.best_iteration} | "
                f"val_PR-AUC={pr_auc:.4f}"
            )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return failure probability for each sample."""
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions at a given threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(
        self, importance_type: str = "gain", top_n: Optional[int] = None
    ) -> pd.DataFrame:
        """Return feature importance as a sorted DataFrame.

        Parameters
        ----------
        importance_type:
            One of 'gain', 'weight', 'cover'.
        top_n:
            If set, return only the top N features.
        """
        raw = self.model.get_booster().get_score(importance_type=importance_type)
        df = (
            pd.DataFrame({"feature": list(raw.keys()), "importance": list(raw.values())})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        if top_n is not None:
            df = df.head(top_n)
        return df

    def get_all_importance_types(self) -> Dict[str, pd.DataFrame]:
        """Return importance DataFrames for all three importance types."""
        return {
            itype: self.get_feature_importance(importance_type=itype)
            for itype in ("gain", "weight", "cover")
        }

    # ------------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------------

    def compute_shap_values(
        self, X: pd.DataFrame, max_samples: int = 2000
    ) -> Tuple[Any, pd.DataFrame]:
        """Compute SHAP values using TreeExplainer.

        Returns
        -------
        shap_values:
            Array of shape (n_samples, n_features).
        X_sample:
            The sample of X used for SHAP computation.
        """
        import shap

        X_sample = X.sample(min(max_samples, len(X)), random_state=42)
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X_sample)
        logger.info(f"SHAP values computed for {len(X_sample)} samples")
        return shap_values, X_sample

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "feature_names": self.feature_names,
            "init_params": self._init_params,
            "best_iteration": self.best_iteration,
            "best_score": self.best_score,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f, protocol=5)
        logger.info(f"XGBoost model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "FailureXGBoost":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        inst = cls(**payload["init_params"])
        inst.model = payload["model"]
        inst.feature_names = payload["feature_names"]
        inst.best_iteration = payload.get("best_iteration", 0)
        inst.best_score = payload.get("best_score", 0.0)
        logger.info(f"XGBoost model loaded from {path}")
        return inst

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_spw(y: np.ndarray) -> float:
        n_neg = int((y == 0).sum())
        n_pos = int((y == 1).sum())
        if n_pos == 0:
            logger.warning("No positive samples found; setting scale_pos_weight=1.0")
            return 1.0
        spw = n_neg / n_pos
        logger.info(
            f"Class distribution: {n_neg} negative / {n_pos} positive | "
            f"scale_pos_weight = {spw:.2f}"
        )
        return spw
