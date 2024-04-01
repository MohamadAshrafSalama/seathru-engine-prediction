"""SHAP-based explainability for XGBoost failure predictions.

Provides summary plots, waterfall plots for individual predictions,
dependence plots, and a ranked feature importance table derived from
mean absolute SHAP values. All plot functions accept an optional output
directory and save figures to disk when provided.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """Wrapper around SHAP TreeExplainer for XGBoost models.

    Parameters
    ----------
    model:
        A fitted FailureXGBoost instance (or any object with .model attribute
        exposing an XGBoost booster).
    max_samples:
        Maximum number of samples to use for SHAP computation.
    output_dir:
        Directory where plots are saved. If None, plots are shown interactively.
    """

    def __init__(
        self,
        model: Any,
        max_samples: int = 2000,
        output_dir: Optional[str] = None,
    ):
        self.model = model
        self.max_samples = max_samples
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self._explainer = None
        self._shap_values: Optional[np.ndarray] = None
        self._X_sample: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Core SHAP computation
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame) -> "SHAPExplainer":
        """Compute SHAP values for a sample of X.

        Parameters
        ----------
        X:
            Feature DataFrame (full dataset or a large representative sample).
        """
        import shap

        X_sample = (
            X.sample(self.max_samples, random_state=42)
            if len(X) > self.max_samples
            else X
        )
        self._X_sample = X_sample

        xgb_model = self.model.model if hasattr(self.model, "model") else self.model
        self._explainer = shap.TreeExplainer(xgb_model)
        self._shap_values = self._explainer.shap_values(X_sample)

        logger.info(
            f"SHAP values computed: shape={self._shap_values.shape} "
            f"on {len(X_sample)} samples"
        )
        return self

    def get_shap_dataframe(self) -> pd.DataFrame:
        """Return SHAP values as a DataFrame aligned to the sample index."""
        self._check_fitted()
        return pd.DataFrame(
            self._shap_values,
            columns=self._X_sample.columns,
            index=self._X_sample.index,
        )

    def feature_importance_table(self, top_n: int = 30) -> pd.DataFrame:
        """Return mean absolute SHAP importance ranked DataFrame.

        Parameters
        ----------
        top_n:
            Number of top features to include.
        """
        self._check_fitted()
        mean_abs = np.abs(self._shap_values).mean(axis=0)
        df = pd.DataFrame({
            "feature": self._X_sample.columns,
            "mean_abs_shap": mean_abs,
        }).sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_summary(
        self,
        max_display: int = 25,
        plot_type: str = "dot",
        filename: str = "shap_summary.png",
    ) -> None:
        """Beeswarm / bar summary plot of global feature importances.

        Parameters
        ----------
        plot_type:
            'dot' for beeswarm, 'bar' for mean absolute bar chart.
        """
        self._check_fitted()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            self._shap_values,
            self._X_sample,
            plot_type=plot_type,
            max_display=max_display,
            show=False,
        )
        plt.tight_layout()
        self._save_or_show(filename)
        plt.close("all")

    def plot_waterfall(
        self,
        sample_idx: int = 0,
        filename: Optional[str] = None,
    ) -> None:
        """Waterfall plot for a single prediction showing each feature's contribution."""
        self._check_fitted()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        fname = filename or f"shap_waterfall_sample{sample_idx}.png"
        expected_value = self._explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = float(expected_value[0])

        explanation = shap.Explanation(
            values=self._shap_values[sample_idx],
            base_values=expected_value,
            data=self._X_sample.iloc[sample_idx].values,
            feature_names=self._X_sample.columns.tolist(),
        )
        shap.plots.waterfall(explanation, show=False)
        plt.tight_layout()
        self._save_or_show(fname)
        plt.close("all")

    def plot_dependence(
        self,
        feature: str,
        interaction_feature: str = "auto",
        filename: Optional[str] = None,
    ) -> None:
        """Dependence plot for a single feature with optional interaction colouring."""
        self._check_fitted()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        fname = filename or f"shap_dependence_{feature}.png"
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(
            feature,
            self._shap_values,
            self._X_sample,
            interaction_index=interaction_feature,
            ax=ax,
            show=False,
        )
        plt.tight_layout()
        self._save_or_show(fname)
        plt.close("all")

    def generate_full_report(self, top_n: int = 25) -> pd.DataFrame:
        """Run all standard plots and return the importance table."""
        self.plot_summary(max_display=top_n, plot_type="dot", filename="shap_summary_dot.png")
        self.plot_summary(max_display=top_n, plot_type="bar", filename="shap_summary_bar.png")
        self.plot_waterfall(sample_idx=0, filename="shap_waterfall_sample0.png")

        importance = self.feature_importance_table(top_n=top_n)
        top_feat = importance.iloc[0]["feature"]
        self.plot_dependence(top_feat, filename=f"shap_dependence_{top_feat}.png")

        logger.info(f"SHAP report generated. Top feature: {top_feat}")
        return importance

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if self._shap_values is None:
            raise RuntimeError("SHAPExplainer not fitted. Call .fit(X) first.")

    def _save_or_show(self, filename: str) -> None:
        import matplotlib.pyplot as plt

        if self.output_dir is not None:
            path = self.output_dir / filename
            plt.savefig(path, dpi=150, bbox_inches="tight")
            logger.info(f"SHAP plot saved to {path}")
        else:
            plt.show()
