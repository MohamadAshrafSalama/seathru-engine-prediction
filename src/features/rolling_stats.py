"""Rolling window statistical features over multiple time horizons.

Computes per-sensor rolling mean, std, skewness, kurtosis, min, max,
range, rate-of-change, and lag features across configurable windows.
Windows are expressed in row counts; at 10-second sampling the presets
correspond to 60 s, 300 s, 1 h, and 24 h.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default windows in row counts (10-second samples)
DEFAULT_WINDOWS = [6, 30, 360, 8640]
DEFAULT_STATS = ["mean", "std", "skew", "kurtosis", "min", "max", "range"]
DEFAULT_ROC_WINDOWS = [6, 30, 360]
DEFAULT_LAGS = [6, 36, 360, 8640]


class RollingFeatureExtractor:
    """Compute rolling window statistics for engine telemetry columns.

    Parameters
    ----------
    windows:
        List of window sizes in row counts.
    statistics:
        Subset of: mean, std, skew, kurtosis, min, max, range.
    min_periods_ratio:
        Minimum fraction of non-NaN values in a window to compute the stat.
    roc_windows:
        Windows over which to compute rate-of-change (first difference / window).
    lag_steps:
        Lag offsets to create direct lag features.
    """

    def __init__(
        self,
        windows: Optional[List[int]] = None,
        statistics: Optional[List[str]] = None,
        min_periods_ratio: float = 0.5,
        roc_windows: Optional[List[int]] = None,
        lag_steps: Optional[List[int]] = None,
    ):
        self.windows = windows or DEFAULT_WINDOWS
        self.statistics = statistics or DEFAULT_STATS
        self.min_periods_ratio = min_periods_ratio
        self.roc_windows = roc_windows or DEFAULT_ROC_WINDOWS
        self.lag_steps = lag_steps or DEFAULT_LAGS

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def extract(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        include_roc: bool = True,
        include_lags: bool = True,
    ) -> pd.DataFrame:
        """Extract all configured features for the given columns.

        Parameters
        ----------
        df:
            Input DataFrame. Index should be datetime or integer.
        columns:
            Columns to compute features for. Defaults to all numeric columns.
        include_roc:
            Whether to append rate-of-change features.
        include_lags:
            Whether to append lag features.

        Returns
        -------
        DataFrame of features aligned to df's index.
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        n_stat_features = len(columns) * len(self.windows) * len(self.statistics)
        logger.info(
            f"Computing rolling features: {len(columns)} sensors x "
            f"{len(self.windows)} windows x {len(self.statistics)} stats "
            f"= {n_stat_features} base features"
        )

        parts = [self._extract_rolling(df, columns)]
        if include_roc:
            parts.append(self._extract_roc(df, columns))
        if include_lags:
            parts.append(self._extract_lags(df, columns))

        result = pd.concat(parts, axis=1)
        logger.info(f"Rolling feature extraction complete: {result.shape[1]} features")
        return result

    def get_feature_names(
        self,
        columns: List[str],
        include_roc: bool = True,
        include_lags: bool = True,
    ) -> List[str]:
        """Return the list of feature names that extract() will produce."""
        names = []
        for col in columns:
            for w in self.windows:
                for stat in self.statistics:
                    names.append(f"{col}_roll{w}_{stat}")
        if include_roc:
            for col in columns:
                for w in self.roc_windows:
                    names.append(f"{col}_roc{w}")
        if include_lags:
            for col in columns:
                for lag in self.lag_steps:
                    names.append(f"{col}_lag{lag}")
        return names

    # ------------------------------------------------------------------
    # Internal steps
    # ------------------------------------------------------------------

    def _extract_rolling(
        self, df: pd.DataFrame, columns: List[str]
    ) -> pd.DataFrame:
        features: Dict[str, pd.Series] = {}

        for col in columns:
            series = df[col]
            for w in self.windows:
                min_p = max(1, int(w * self.min_periods_ratio))
                roller = series.rolling(window=w, min_periods=min_p)

                for stat in self.statistics:
                    key = f"{col}_roll{w}_{stat}"
                    if stat == "mean":
                        features[key] = roller.mean()
                    elif stat == "std":
                        features[key] = roller.std()
                    elif stat == "skew":
                        features[key] = roller.skew()
                    elif stat == "kurtosis":
                        features[key] = roller.kurt()
                    elif stat == "min":
                        features[key] = roller.min()
                    elif stat == "max":
                        features[key] = roller.max()
                    elif stat == "range":
                        features[key] = roller.max() - roller.min()
                    else:
                        logger.warning(f"Unknown statistic requested: {stat}")

        return pd.DataFrame(features, index=df.index)

    def _extract_roc(
        self, df: pd.DataFrame, columns: List[str]
    ) -> pd.DataFrame:
        """Compute normalised rate-of-change: (x[t] - x[t-w]) / w."""
        features: Dict[str, pd.Series] = {}
        for col in columns:
            for w in self.roc_windows:
                features[f"{col}_roc{w}"] = df[col].diff(w) / w
        return pd.DataFrame(features, index=df.index)

    def _extract_lags(
        self, df: pd.DataFrame, columns: List[str]
    ) -> pd.DataFrame:
        """Create direct lag features."""
        features: Dict[str, pd.Series] = {}
        for col in columns:
            for lag in self.lag_steps:
                features[f"{col}_lag{lag}"] = df[col].shift(lag)
        return pd.DataFrame(features, index=df.index)
