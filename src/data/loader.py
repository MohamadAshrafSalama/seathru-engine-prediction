"""Telemetry data loading from CSV and Parquet with schema validation.

Supports date-range filtering, multi-file concatenation, and sensor
column presence checks. Returns a datetime-indexed DataFrame ready for
preprocessing.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "timestamp",
    "rpm",
    "oil_pressure",
    "coolant_temp",
    "exhaust_temp",
    "vibration",
    "fuel_flow",
]

SENSOR_BOUNDS: Dict[str, Tuple[float, float]] = {
    "rpm":          (0.0,  1200.0),
    "oil_pressure": (0.0,    12.0),
    "coolant_temp": (20.0,  120.0),
    "exhaust_temp": (100.0, 700.0),
    "vibration":    (0.0,    50.0),
    "fuel_flow":    (0.0,   400.0),
}


class SchemaError(ValueError):
    """Raised when the loaded DataFrame does not match the expected schema."""


class TelemetryLoader:
    """Load engine telemetry from CSV or Parquet files.

    Parameters
    ----------
    required_columns:
        Column names that must be present after loading.
    sensor_bounds:
        Physical min/max per sensor column for sanity checking.
    timestamp_col:
        Name of the timestamp column before it becomes the index.
    infer_datetime:
        Whether to parse the timestamp column automatically.
    """

    def __init__(
        self,
        required_columns: Optional[List[str]] = None,
        sensor_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        timestamp_col: str = "timestamp",
        infer_datetime: bool = True,
    ):
        self.required_columns = required_columns or REQUIRED_COLUMNS
        self.sensor_bounds = sensor_bounds or SENSOR_BOUNDS
        self.timestamp_col = timestamp_col
        self.infer_datetime = infer_datetime

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def load(
        self,
        path: Union[str, Path],
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load a single file and return a validated, indexed DataFrame.

        Parameters
        ----------
        path:
            Path to a .csv or .parquet file.
        start:
            Optional ISO-8601 start timestamp for date-range filtering.
        end:
            Optional ISO-8601 end timestamp for date-range filtering.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Telemetry file not found: {path}")

        logger.info(f"Loading telemetry from {path}")
        if path.suffix.lower() in {".parquet", ".pq"}:
            df = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path, low_memory=False)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

        df = self._set_datetime_index(df)
        self._validate_schema(df)
        df = self._filter_date_range(df, start, end)
        df = self._sort_and_deduplicate(df)

        out_of_bounds = self._check_physical_bounds(df)
        if out_of_bounds:
            logger.warning(
                f"Physical bound violations detected in: {out_of_bounds}. "
                "Values outside bounds will be set to NaN in preprocessing."
            )

        logger.info(
            f"Loaded {len(df):,} rows over "
            f"{df.index.min()} to {df.index.max()}"
        )
        return df

    def load_directory(
        self,
        directory: Union[str, Path],
        pattern: str = "*.parquet",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load and concatenate all matching files in a directory.

        Parameters
        ----------
        directory:
            Directory to search for telemetry files.
        pattern:
            Glob pattern to match files.
        """
        directory = Path(directory)
        files = sorted(directory.glob(pattern))
        if not files:
            # fall back to CSV
            files = sorted(directory.glob("*.csv"))
        if not files:
            raise FileNotFoundError(
                f"No files matching '{pattern}' found in {directory}"
            )

        logger.info(f"Found {len(files)} files in {directory}")
        frames = [self.load(f, start=start, end=end) for f in files]
        combined = pd.concat(frames).sort_index()
        combined = combined[~combined.index.duplicated(keep="first")]
        logger.info(f"Combined dataset: {len(combined):,} rows")
        return combined

    def load_with_labels(
        self,
        telemetry_path: Union[str, Path],
        failure_csv: Union[str, Path],
        lead_time_days: int = 240,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Load telemetry and generate binary failure labels.

        Labels are 1 for any timestamp within `lead_time_days` before a
        recorded failure event, 0 otherwise.

        Parameters
        ----------
        failure_csv:
            CSV with a single column ``failure_timestamp`` of ISO-8601 dates.
        """
        df = self.load(telemetry_path, start=start, end=end)
        failure_df = pd.read_csv(failure_csv, parse_dates=["failure_timestamp"])
        failure_dates = pd.DatetimeIndex(failure_df["failure_timestamp"])

        labels = pd.Series(0, index=df.index, name="failure_within_horizon")
        horizon = pd.Timedelta(days=lead_time_days)
        for fd in failure_dates:
            mask = (df.index >= fd - horizon) & (df.index < fd)
            labels[mask] = 1

        pos_rate = labels.mean()
        logger.info(
            f"Label generation: {labels.sum():,} positive / {len(labels):,} total "
            f"({pos_rate:.2%} positive rate, {len(failure_dates)} failure events)"
        )
        return df, labels

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _set_datetime_index(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.timestamp_col not in df.columns:
            if isinstance(df.index, pd.DatetimeIndex):
                return df
            raise SchemaError(
                f"Timestamp column '{self.timestamp_col}' not found and index is not datetime."
            )
        if self.infer_datetime:
            df[self.timestamp_col] = pd.to_datetime(
                df[self.timestamp_col], infer_datetime_format=True, utc=False
            )
        df = df.set_index(self.timestamp_col)
        return df

    def _validate_schema(self, df: pd.DataFrame) -> None:
        sensor_cols = [c for c in self.required_columns if c != self.timestamp_col]
        missing = [c for c in sensor_cols if c not in df.columns]
        if missing:
            raise SchemaError(f"Missing required sensor columns: {missing}")

        non_numeric = [
            c for c in sensor_cols
            if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
        ]
        if non_numeric:
            logger.warning(
                f"Non-numeric sensor columns detected: {non_numeric}. "
                "Attempting coercion to float."
            )
            for c in non_numeric:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    def _filter_date_range(
        self,
        df: pd.DataFrame,
        start: Optional[str],
        end: Optional[str],
    ) -> pd.DataFrame:
        if start is not None:
            df = df[df.index >= pd.Timestamp(start)]
        if end is not None:
            df = df[df.index <= pd.Timestamp(end)]
        return df

    def _sort_and_deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_index()
        n_dupes = df.index.duplicated().sum()
        if n_dupes > 0:
            logger.warning(f"Dropping {n_dupes} duplicate timestamps")
            df = df[~df.index.duplicated(keep="first")]
        return df

    def _check_physical_bounds(self, df: pd.DataFrame) -> List[str]:
        violations = []
        for col, (lo, hi) in self.sensor_bounds.items():
            if col not in df.columns:
                continue
            out = ((df[col] < lo) | (df[col] > hi)).sum()
            if out > 0:
                violations.append(f"{col}({out})")
        return violations
