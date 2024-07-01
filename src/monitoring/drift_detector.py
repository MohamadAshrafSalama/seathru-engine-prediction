"""Feature distribution drift detection using PSI and KS-test.

Population Stability Index (PSI) measures how much a distribution has
shifted relative to a reference. Kolmogorov-Smirnov (KS) test provides a
p-value for the hypothesis that two samples come from the same distribution.

Both are computed per feature. A summary drift score is produced as the
fraction of features exceeding their respective thresholds.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-8,
) -> float:
    """Compute Population Stability Index between two distributions.

    PSI < 0.10: no significant shift
    PSI 0.10–0.20: moderate shift — monitor
    PSI > 0.20: significant shift — action required

    Parameters
    ----------
    reference:
        1-D array from the training/reference period.
    current:
        1-D array from the current monitoring window.
    n_bins:
        Number of histogram bins (derived from reference quantiles).
    epsilon:
        Small constant to avoid log(0).

    Returns
    -------
    PSI scalar value.
    """
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) < 10 or len(current) < 10:
        return 0.0

    breakpoints = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
    breakpoints[0] -= 1e-6
    breakpoints[-1] += 1e-6

    ref_counts, _ = np.histogram(reference, bins=breakpoints)
    cur_counts, _ = np.histogram(current, bins=breakpoints)

    ref_pct = ref_counts / (ref_counts.sum() + epsilon)
    cur_pct = cur_counts / (cur_counts.sum() + epsilon)

    ref_pct = np.clip(ref_pct, epsilon, None)
    cur_pct = np.clip(cur_pct, epsilon, None)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi


def compute_ks_test(
    reference: np.ndarray,
    current: np.ndarray,
) -> Tuple[float, float]:
    """Run KS two-sample test.

    Returns
    -------
    (statistic, p_value)
    """
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) < 5 or len(current) < 5:
        return 0.0, 1.0
    stat, pval = ks_2samp(reference, current)
    return float(stat), float(pval)


class DriftDetector:
    """Monitor feature distributions for drift versus a reference window.

    Parameters
    ----------
    psi_threshold:
        PSI value above which a feature is considered drifted.
    ks_alpha:
        KS test significance level below which drift is flagged.
    n_bins:
        Histogram bins for PSI computation.
    drift_feature_fraction:
        Fraction of drifted features that triggers a global drift alert.
    """

    def __init__(
        self,
        psi_threshold: float = 0.20,
        ks_alpha: float = 0.05,
        n_bins: int = 10,
        drift_feature_fraction: float = 0.20,
    ):
        self.psi_threshold = psi_threshold
        self.ks_alpha = ks_alpha
        self.n_bins = n_bins
        self.drift_feature_fraction = drift_feature_fraction
        self._reference: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Reference fitting
    # ------------------------------------------------------------------

    def fit_reference(self, df: pd.DataFrame) -> None:
        """Store reference distributions from training data.

        Parameters
        ----------
        df:
            Representative reference DataFrame (e.g. training set features).
        """
        self._reference = df.select_dtypes(include=[np.number]).copy()
        logger.info(
            f"Reference distributions stored: {self._reference.shape[1]} features, "
            f"{len(self._reference):,} rows"
        )

    # ------------------------------------------------------------------
    # Drift scoring
    # ------------------------------------------------------------------

    def compute_drift_report(
        self,
        current: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Compute PSI and KS statistics for all features.

        Parameters
        ----------
        current:
            Current monitoring window DataFrame.
        columns:
            Subset of features to check. Defaults to all shared numeric columns.

        Returns
        -------
        DataFrame with columns: feature, psi, ks_stat, ks_pvalue,
        psi_drifted, ks_drifted, drifted.
        """
        if self._reference is None:
            raise RuntimeError("DriftDetector not fitted. Call fit_reference() first.")

        cols = columns or [
            c for c in self._reference.columns if c in current.columns
        ]
        rows = []
        for col in cols:
            ref_vals = self._reference[col].values
            cur_vals = current[col].values if col in current.columns else np.array([])

            psi = compute_psi(ref_vals, cur_vals, n_bins=self.n_bins)
            ks_stat, ks_pval = compute_ks_test(ref_vals, cur_vals)

            psi_flag = psi > self.psi_threshold
            ks_flag = ks_pval < self.ks_alpha

            rows.append({
                "feature": col,
                "psi": psi,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pval,
                "psi_drifted": psi_flag,
                "ks_drifted": ks_flag,
                "drifted": psi_flag or ks_flag,
            })

        report = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
        return report

    def is_drifted(
        self, current: pd.DataFrame, columns: Optional[List[str]] = None
    ) -> Tuple[bool, Dict]:
        """Return True if global drift is detected above the feature fraction threshold.

        Returns
        -------
        (is_drifted, summary_dict)
        """
        report = self.compute_drift_report(current, columns=columns)
        drift_fraction = report["drifted"].mean()
        psi_mean = report["psi"].mean()
        ks_min_pval = report["ks_pvalue"].min()

        global_drift = drift_fraction >= self.drift_feature_fraction

        summary = {
            "global_drift": global_drift,
            "drift_feature_fraction": float(drift_fraction),
            "mean_psi": float(psi_mean),
            "min_ks_pvalue": float(ks_min_pval),
            "n_drifted_features": int(report["drifted"].sum()),
            "n_total_features": len(report),
            "top_drifted_features": report[report["drifted"]]["feature"].tolist()[:10],
        }

        if global_drift:
            logger.warning(
                f"Distribution drift detected: {drift_fraction:.1%} of features drifted "
                f"(threshold={self.drift_feature_fraction:.1%})"
            )
        else:
            logger.info(
                f"Drift check: {drift_fraction:.1%} features drifted — within limits"
            )

        return global_drift, summary

