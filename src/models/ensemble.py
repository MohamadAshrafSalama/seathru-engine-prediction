"""Weighted ensemble of XGBoost and LSTM with Platt scaling calibration.

Weight optimisation is done via Optuna over the validation set. Platt
scaling fits a logistic regression on the ensemble probabilities to
correct systematic over- or under-confidence.
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, average_precision_score

logger = logging.getLogger(__name__)


class FailureEnsemble:
    """Combine XGBoost and LSTM probabilities with learned weights.

    Parameters
    ----------
    xgb_weight:
        Initial weight for XGBoost probabilities.
    lstm_weight:
        Initial weight for LSTM probabilities (should sum to 1 with xgb_weight).
    threshold:
        Classification threshold on the (calibrated) ensemble probability.
    platt_scaling:
        If True, fit a logistic regression calibrator on validation probabilities.
    """

    def __init__(
        self,
        xgb_weight: float = 0.55,
        lstm_weight: float = 0.45,
        threshold: float = 0.50,
        platt_scaling: bool = True,
    ):
        self.xgb_weight = xgb_weight
        self.lstm_weight = lstm_weight
        self.threshold = threshold
        self.platt_scaling = platt_scaling
        self._calibrator: Optional[LogisticRegression] = None

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_proba(
        self,
        xgb_proba: np.ndarray,
        lstm_proba: np.ndarray,
    ) -> np.ndarray:
        """Return calibrated ensemble failure probabilities."""
        raw = self.xgb_weight * xgb_proba + self.lstm_weight * lstm_proba
        if self._calibrator is not None:
            raw = self._calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
        return raw

    def predict(
        self,
        xgb_proba: np.ndarray,
        lstm_proba: np.ndarray,
    ) -> np.ndarray:
        return (self.predict_proba(xgb_proba, lstm_proba) >= self.threshold).astype(int)

    # ------------------------------------------------------------------
    # Weight optimisation
    # ------------------------------------------------------------------

    def optimize_weights_optuna(
        self,
        xgb_proba: np.ndarray,
        lstm_proba: np.ndarray,
        y_true: np.ndarray,
        n_trials: int = 80,
        metric: str = "pr_auc",
    ) -> Tuple[float, float]:
        """Search for optimal ensemble weights using Optuna.

        Parameters
        ----------
        metric:
            'f1' or 'pr_auc' — objective maximised during search.

        Returns
        -------
        (xgb_weight, lstm_weight)
        """
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            logger.warning("Optuna not available; falling back to grid search.")
            return self.optimize_weights_grid(xgb_proba, lstm_proba, y_true)

        def objective(trial: "optuna.Trial") -> float:
            w = trial.suggest_float("xgb_weight", 0.05, 0.95)
            combined = w * xgb_proba + (1 - w) * lstm_proba
            if metric == "pr_auc":
                return float(average_precision_score(y_true, combined))
            preds = (combined >= 0.5).astype(int)
            return float(f1_score(y_true, preds, zero_division=0))

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_w = study.best_params["xgb_weight"]
        self.xgb_weight = best_w
        self.lstm_weight = 1.0 - best_w
        logger.info(
            f"Optuna weight search: XGBoost={best_w:.3f}, LSTM={1 - best_w:.3f}, "
            f"best_{metric}={study.best_value:.4f}"
        )
        return self.xgb_weight, self.lstm_weight

    def optimize_weights_grid(
        self,
        xgb_proba: np.ndarray,
        lstm_proba: np.ndarray,
        y_true: np.ndarray,
    ) -> Tuple[float, float]:
        """Grid search over ensemble weights (fallback to Optuna)."""
        best_score, best_w = -1.0, 0.5
        for w in np.linspace(0.05, 0.95, 19):
            combined = w * xgb_proba + (1 - w) * lstm_proba
            preds = (combined >= 0.5).astype(int)
            score = float(f1_score(y_true, preds, zero_division=0))
            if score > best_score:
                best_score, best_w = score, float(w)
        self.xgb_weight = best_w
        self.lstm_weight = 1.0 - best_w
        logger.info(
            f"Grid weight search: XGBoost={best_w:.2f}, LSTM={1 - best_w:.2f}, "
            f"F1={best_score:.4f}"
        )
        return self.xgb_weight, self.lstm_weight

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def fit_calibration(
        self,
        xgb_proba: np.ndarray,
        lstm_proba: np.ndarray,
        y_true: np.ndarray,
    ) -> None:
        """Fit Platt scaling calibrator on validation predictions."""
        raw = self.xgb_weight * xgb_proba + self.lstm_weight * lstm_proba
        self._calibrator = LogisticRegression(C=1.0, max_iter=1000)
        self._calibrator.fit(raw.reshape(-1, 1), y_true)
        cal_proba = self._calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
        pr_auc_before = average_precision_score(y_true, raw)
        pr_auc_after = average_precision_score(y_true, cal_proba)
        logger.info(
            f"Platt calibration: PR-AUC {pr_auc_before:.4f} -> {pr_auc_after:.4f}"
        )

    # ------------------------------------------------------------------
    # Threshold optimisation
    # ------------------------------------------------------------------

    def optimize_threshold(
        self,
        xgb_proba: np.ndarray,
        lstm_proba: np.ndarray,
        y_true: np.ndarray,
        target_precision: float = 0.90,
    ) -> float:
        """Find the threshold that maximises recall at the target precision.

        Falls back to max-F1 threshold if target precision is unachievable.
        """
        proba = self.predict_proba(xgb_proba, lstm_proba)
        precision, recall, thresholds = precision_recall_curve(y_true, proba)

        valid = precision[:-1] >= target_precision
        if valid.any():
            best_idx = int(np.where(valid)[0][np.argmax(recall[:-1][valid])])
        else:
            logger.warning(
                f"Cannot achieve {target_precision:.0%} precision; using max-F1 threshold."
            )
            f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
            best_idx = int(np.argmax(f1))

        self.threshold = float(thresholds[best_idx])
        logger.info(
            f"Threshold optimised: {self.threshold:.4f} | "
            f"precision={precision[best_idx]:.3f} | recall={recall[best_idx]:.3f}"
        )
        return self.threshold

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def disagreement_rate(
        self,
        xgb_proba: np.ndarray,
        lstm_proba: np.ndarray,
    ) -> float:
        """Fraction of samples where the two models disagree."""
        xgb_pred = (xgb_proba >= self.threshold).astype(int)
        lstm_pred = (lstm_proba >= self.threshold).astype(int)
        return float((xgb_pred != lstm_pred).mean())

    def get_config(self) -> Dict:
        return {
            "xgb_weight": self.xgb_weight,
            "lstm_weight": self.lstm_weight,
            "threshold": self.threshold,
            "platt_scaling": self.platt_scaling,
            "calibrated": self._calibrator is not None,
        }

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "xgb_weight": self.xgb_weight,
                    "lstm_weight": self.lstm_weight,
                    "threshold": self.threshold,
                    "platt_scaling": self.platt_scaling,
                    "calibrator": self._calibrator,
                },
                f, protocol=5,
            )
        logger.info(f"Ensemble config saved to {path}")

    @classmethod
    def load(cls, path: str) -> "FailureEnsemble":
        with open(path, "rb") as f:
            data = pickle.load(f)
        inst = cls(
            xgb_weight=data["xgb_weight"],
            lstm_weight=data["lstm_weight"],
            threshold=data["threshold"],
            platt_scaling=data["platt_scaling"],
        )
        inst._calibrator = data.get("calibrator")
        logger.info(f"Ensemble config loaded from {path}")
        return inst
