"""Cross-sensor correlation and lag features.

Computes pairwise cross-correlation functions (CCF) between sensor pairs,
identifies the optimal lag (argmax of CCF), and produces rolling correlation
coefficients over a configurable window.

These features capture degradation signatures that manifest as changes in
the coupling between sensors — for example, the correlation between oil
pressure and vibration breaks down during bearing wear.
"""

import itertools
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _cross_correlation(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute normalised cross-correlation for lags in [-max_lag, +max_lag].

    Returns an array of length 2*max_lag+1 with correlation coefficients.
    """
    x = (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)
    y = (y - np.nanmean(y)) / (np.nanstd(y) + 1e-12)
    n = len(x)
    lags = range(-max_lag, max_lag + 1)
    ccf = []
    for lag in lags:
        if lag >= 0:
            a, b = x[: n - lag], y[lag:]
        else:
            a, b = x[-lag:], y[: n + lag]
        valid = ~(np.isnan(a) | np.isnan(b))
        if valid.sum() < 5:
            ccf.append(0.0)
        else:
            ccf.append(float(np.corrcoef(a[valid], b[valid])[0, 1]))
    return np.array(ccf)


class CrossSensorFeatureExtractor:
    """Pairwise cross-correlation and rolling correlation between sensors.

    Parameters
    ----------
    max_lag_steps:
        Maximum lag (in row counts) for CCF computation.
    rolling_window:
        Window size (rows) for rolling correlation coefficient.
    min_correlation:
        Minimum absolute baseline correlation to include a pair. Pairs
        below this threshold are skipped to reduce dimensionality.
    pairs:
        Explicit list of (col_a, col_b) tuples. If None, all pairs used.
    """

    def __init__(
        self,
        max_lag_steps: int = 60,
        rolling_window: int = 360,
        min_correlation: float = 0.10,
        pairs: Optional[List[Tuple[str, str]]] = None,
    ):
        self.max_lag_steps = max_lag_steps
        self.rolling_window = rolling_window
        self.min_correlation = min_correlation
        self.pairs = pairs

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def extract(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Extract cross-sensor features for all column pairs.

        Parameters
        ----------
        df:
            Input DataFrame.
        columns:
            Sensor columns to pair up. Defaults to all numeric.

        Returns
        -------
        DataFrame with per-pair features aligned to df's index.
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        pairs = self.pairs or list(itertools.combinations(columns, 2))
        logger.info(
            f"Computing cross-sensor features for {len(pairs)} sensor pairs"
        )

        feature_parts: List[pd.DataFrame] = []

        for col_a, col_b in pairs:
            part = self._extract_pair(df[col_a], df[col_b])
            if part is not None:
                feature_parts.append(part)

        if not feature_parts:
            logger.warning("No cross-sensor features produced (all pairs filtered out).")
            return pd.DataFrame(index=df.index)

        result = pd.concat(feature_parts, axis=1)
        logger.info(f"Cross-sensor features: {result.shape[1]} features from {len(feature_parts)} pairs")
        return result

    def compute_ccf(
        self,
        col_a: pd.Series,
        col_b: pd.Series,
    ) -> Tuple[np.ndarray, np.ndarray, int, float]:
        """Compute full CCF between two series.

        Returns
        -------
        lags, ccf_values, optimal_lag_steps, max_ccf
        """
        x = col_a.values
        y = col_b.values
        ccf_vals = _cross_correlation(x, y, self.max_lag_steps)
        lag_range = np.arange(-self.max_lag_steps, self.max_lag_steps + 1)
        best_idx = int(np.argmax(np.abs(ccf_vals)))
        optimal_lag = int(lag_range[best_idx])
        max_ccf = float(ccf_vals[best_idx])
        return lag_range, ccf_vals, optimal_lag, max_ccf

    # ------------------------------------------------------------------
    # Per-pair feature extraction
    # ------------------------------------------------------------------

    def _extract_pair(
        self, col_a: pd.Series, col_b: pd.Series
    ) -> Optional[pd.DataFrame]:
        name_a = col_a.name
        name_b = col_b.name
        prefix = f"{name_a}_X_{name_b}"

        # Baseline correlation check
        valid = ~(col_a.isna() | col_b.isna())
        if valid.sum() < max(50, self.max_lag_steps * 2):
            return None
        base_corr = float(
            np.corrcoef(col_a.values[valid], col_b.values[valid])[0, 1]
        )
        if abs(base_corr) < self.min_correlation:
            logger.debug(
                f"Skipping pair ({name_a}, {name_b}): base correlation {base_corr:.3f} "
                f"below threshold {self.min_correlation}"
            )
            return None

        features: Dict[str, pd.Series] = {}

        # Static CCF-derived features (scalar, broadcast to full index)
        _, ccf_vals, opt_lag, max_ccf = self.compute_ccf(col_a, col_b)
        n = len(col_a)

        features[f"{prefix}_opt_lag"] = pd.Series(
            np.full(n, opt_lag), index=col_a.index
        )
        features[f"{prefix}_max_ccf"] = pd.Series(
            np.full(n, max_ccf), index=col_a.index
        )
        features[f"{prefix}_baseline_corr"] = pd.Series(
            np.full(n, base_corr), index=col_a.index
        )

        # Rolling Pearson correlation
        roll_corr = col_a.rolling(self.rolling_window, min_periods=30).corr(col_b)
        features[f"{prefix}_roll_corr"] = roll_corr

        # Change in rolling correlation from baseline
        features[f"{prefix}_corr_delta"] = roll_corr - base_corr

        # Lagged ratio (col_a shifted by optimal lag vs col_b)
        if opt_lag != 0:
            shifted = col_a.shift(abs(opt_lag)) if opt_lag > 0 else col_b.shift(abs(opt_lag))
            features[f"{prefix}_lag_ratio"] = col_a / (shifted.replace(0, np.nan) + 1e-10)

        return pd.DataFrame(features, index=col_a.index)
