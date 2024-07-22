"""Telemetry preprocessing: gap filling, outlier removal, normalisation.

Handles sensor dropouts (long stretches of identical or NaN values),
applies forward-fill followed by linear interpolation for short gaps,
removes statistical outliers, and normalises each sensor channel to [0, 1].
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)

SENSOR_BOUNDS: Dict[str, Tuple[float, float]] = {
    "rpm":          (0.0,  1200.0),
    "oil_pressure": (0.0,    12.0),
    "coolant_temp": (20.0,  120.0),
    "exhaust_temp": (100.0, 700.0),
    "vibration":    (0.0,    50.0),
    "fuel_flow":    (0.0,   400.0),
}


class TelemetryPreprocessor:
    """Clean and normalise raw engine telemetry.

    Parameters
    ----------
    sensor_bounds:
        Physical valid range per sensor. Values outside are set to NaN
        before interpolation.
    max_gap_seconds:
        Gaps longer than this (in seconds) are not interpolated; they
        stay NaN and are handled by downstream imputation.
    outlier_sigma:
        Z-score threshold for outlier removal within each column.
    normalization:
        'minmax' scales each column to [0, 1] using training statistics.
        'none' skips normalisation.
    dropout_window:
        Number of consecutive identical readings that signals a sensor
        dropout. Affected values are replaced with NaN.
    """

    def __init__(
        self,
        sensor_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        max_gap_seconds: int = 300,
        outlier_sigma: float = 3.5,
        normalization: str = "minmax",
        dropout_window: int = 30,
    ):
        self.sensor_bounds = sensor_bounds or SENSOR_BOUNDS
        self.max_gap_seconds = max_gap_seconds
        self.outlier_sigma = outlier_sigma
        self.normalization = normalization
        self.dropout_window = dropout_window
        self._scalers: Dict[str, MinMaxScaler] = {}
        self._col_stats: Dict[str, Dict[str, float]] = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit_transform(
        self,
        df: pd.DataFrame,
        sensor_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Fit preprocessing parameters on df and return cleaned data."""
        sensor_cols = sensor_cols or self._infer_sensor_cols(df)
        df = df.copy()
        df = self._clip_physical_bounds(df, sensor_cols)
        df = self._detect_and_remove_dropouts(df, sensor_cols)
        df = self._fill_gaps(df, sensor_cols)
        df = self._remove_outliers(df, sensor_cols)
        df = self._fit_and_normalise(df, sensor_cols)
        self._report_nan_summary(df, sensor_cols)
        return df

    def transform(
        self,
        df: pd.DataFrame,
        sensor_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Apply previously fitted preprocessing to new data."""
        if not self._scalers and self.normalization == "minmax":
            raise RuntimeError("Preprocessor not fitted. Call fit_transform first.")
        sensor_cols = sensor_cols or self._infer_sensor_cols(df)
        df = df.copy()
        df = self._clip_physical_bounds(df, sensor_cols)
        df = self._detect_and_remove_dropouts(df, sensor_cols)
        df = self._fill_gaps(df, sensor_cols)
        df = self._remove_outliers_transform(df, sensor_cols)
        df = self._apply_normalise(df, sensor_cols)
        return df

    # ------------------------------------------------------------------
    # Step implementations
    # ------------------------------------------------------------------

    def _clip_physical_bounds(
        self, df: pd.DataFrame, cols: List[str]
    ) -> pd.DataFrame:
        n_clipped = 0
        for col in cols:
            if col not in self.sensor_bounds:
                continue
            lo, hi = self.sensor_bounds[col]
            mask = (df[col] < lo) | (df[col] > hi)
            n_clipped += mask.sum()
            df.loc[mask, col] = np.nan
        if n_clipped > 0:
            logger.debug(f"Clipped {n_clipped} out-of-bounds readings to NaN")
        return df

    def _detect_and_remove_dropouts(
        self, df: pd.DataFrame, cols: List[str]
    ) -> pd.DataFrame:
        total_dropped = 0
        for col in cols:
            series = df[col]
            # Find runs of identical values (stuck sensor)
            diffs = series.diff().fillna(1)
            is_stuck = (diffs == 0)
            # Mark runs >= dropout_window as dropout
            run_id = (~is_stuck).cumsum()
            run_lengths = is_stuck.groupby(run_id).transform("sum")
            dropout_mask = is_stuck & (run_lengths >= self.dropout_window)
            n = dropout_mask.sum()
            if n > 0:
                df.loc[dropout_mask, col] = np.nan
                total_dropped += n
        if total_dropped > 0:
            logger.info(
                f"Sensor dropout removal: {total_dropped} values nulled "
                f"(stuck >= {self.dropout_window} steps)"
            )
        return df

    def _fill_gaps(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """Forward-fill short gaps then linear interpolate.

        Gaps longer than max_gap_seconds are left as NaN.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            df[cols] = df[cols].ffill().interpolate(method="linear", limit_direction="forward")
            return df

        # Compute gap duration per row
        time_diffs = df.index.to_series().diff().dt.total_seconds().fillna(0)
        short_gap_mask = time_diffs <= self.max_gap_seconds

        # Forward-fill (no limit to handle non-uniform sampling)
        df[cols] = df[cols].ffill()

        # Linear interpolate only within short-gap regions
        # Mark long-gap positions back to NaN
        long_gap_starts = time_diffs[~short_gap_mask].index
        for col in cols:
            for ts in long_gap_starts:
                loc = df.index.get_loc(ts)
                if loc > 0 and pd.isna(df.iloc[loc][col]):
                    df.iloc[loc, df.columns.get_loc(col)] = np.nan

        df[cols] = df[cols].interpolate(method="time", limit_direction="both")
        return df

    def _remove_outliers(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        self._col_stats = {}
        for col in cols:
            mu = df[col].mean()
            sigma = df[col].std()
            self._col_stats[col] = {"mean": mu, "std": sigma}
            if sigma == 0:
                continue
            z = (df[col] - mu) / sigma
            mask = z.abs() > self.outlier_sigma
            n = mask.sum()
            if n > 0:
                df.loc[mask, col] = np.nan
                logger.debug(f"Outlier removal [{col}]: {n} values removed (|z| > {self.outlier_sigma})")
        # Re-interpolate after outlier removal
        df[cols] = df[cols].interpolate(method="linear", limit_direction="both")
        return df

    def _remove_outliers_transform(
        self, df: pd.DataFrame, cols: List[str]
    ) -> pd.DataFrame:
        for col in cols:
            if col not in self._col_stats:
                continue
            mu = self._col_stats[col]["mean"]
            sigma = self._col_stats[col]["std"]
            if sigma == 0:
                continue
            z = (df[col] - mu) / sigma
            df.loc[z.abs() > self.outlier_sigma, col] = np.nan
        df[cols] = df[cols].interpolate(method="linear", limit_direction="both")
        return df

    def _fit_and_normalise(
        self, df: pd.DataFrame, cols: List[str]
    ) -> pd.DataFrame:
        if self.normalization != "minmax":
            return df
        for col in cols:
            scaler = MinMaxScaler(feature_range=(0.0, 1.0))
            valid = df[[col]].dropna()
            if len(valid) == 0:
                continue
            scaler.fit(valid)
            self._scalers[col] = scaler
            df[col] = scaler.transform(df[[col]]).ravel()
        logger.info(f"MinMax normalization fitted and applied to {len(self._scalers)} columns")
        return df

    def _apply_normalise(
        self, df: pd.DataFrame, cols: List[str]
    ) -> pd.DataFrame:
        if self.normalization != "minmax":
            return df
        for col in cols:
            if col not in self._scalers:
                continue
            df[col] = self._scalers[col].transform(df[[col]]).ravel()
        return df

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _infer_sensor_cols(self, df: pd.DataFrame) -> List[str]:
        return df.select_dtypes(include=[np.number]).columns.tolist()

    def _report_nan_summary(self, df: pd.DataFrame, cols: List[str]) -> None:
        nan_counts = df[cols].isna().sum()
        non_zero = nan_counts[nan_counts > 0]
        if len(non_zero) == 0:
            logger.info("Preprocessing complete. No remaining NaN values.")
        else:
            logger.warning(
                f"Remaining NaN values after preprocessing:\n{non_zero.to_string()}"
            )

    def get_scaler(self, col: str) -> Optional[MinMaxScaler]:
        return self._scalers.get(col)

    def get_column_stats(self, col: str) -> Dict[str, float]:
        return self._col_stats.get(col, {})

