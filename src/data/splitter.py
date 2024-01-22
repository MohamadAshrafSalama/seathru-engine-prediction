"""Temporal train/validation/test splitting for time-series data.

Splits respect chronological order: no future data leaks into training.
Provides indices, date-range metadata, and optional lead-time bucket
stratification for imbalanced failure labels.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Split:
    """Container for one dataset partition."""

    X: pd.DataFrame
    y: pd.Series
    start: pd.Timestamp
    end: pd.Timestamp
    n_positive: int
    n_total: int

    @property
    def positive_rate(self) -> float:
        return self.n_positive / max(self.n_total, 1)


class TemporalSplitter:
    """Chronological train/val/test splitter for telemetry time-series.

    Parameters
    ----------
    train_frac:
        Fraction of data assigned to training.
    val_frac:
        Fraction of data assigned to validation.
    test_frac:
        Remaining fraction used for testing. Must sum to 1 with the others.
    gap_periods:
        Number of rows to drop between train/val and val/test boundaries
        to avoid label leakage from the rolling feature windows.
    """

    def __init__(
        self,
        train_frac: float = 0.70,
        val_frac: float = 0.15,
        test_frac: float = 0.15,
        gap_periods: int = 8640,
    ):
        if not abs(train_frac + val_frac + test_frac - 1.0) < 1e-6:
            raise ValueError("train_frac + val_frac + test_frac must equal 1.0")
        self.train_frac = train_frac
        self.val_frac = val_frac
        self.test_frac = test_frac
        self.gap_periods = gap_periods

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Tuple[Split, Split, Split]:
        """Split X and y into train, validation, and test partitions.

        Parameters
        ----------
        X:
            Feature DataFrame with a DatetimeIndex.
        y:
            Label Series with the same index as X.

        Returns
        -------
        Tuple of (train_split, val_split, test_split).
        """
        n = len(X)
        train_end = int(n * self.train_frac)
        val_end = int(n * (self.train_frac + self.val_frac))

        train_idx = range(0, train_end)
        val_idx = range(min(train_end + self.gap_periods, n), val_end)
        test_idx = range(min(val_end + self.gap_periods, n), n)

        train = self._make_split(X, y, train_idx)
        val = self._make_split(X, y, val_idx)
        test = self._make_split(X, y, test_idx)

        self._log_split_summary(train, val, test)
        return train, val, test

    def split_cv(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_folds: int = 5,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate expanding-window cross-validation folds.

        Each fold's training set expands to include all data up to the
        fold boundary. Validation sets are non-overlapping.

        Returns
        -------
        List of (train_indices, val_indices) arrays.
        """
        n = len(X)
        fold_size = n // (n_folds + 1)
        folds = []

        for k in range(n_folds):
            train_end = fold_size * (k + 1)
            val_start = train_end + self.gap_periods
            val_end = val_start + fold_size
            val_end = min(val_end, n)
            if val_start >= n:
                break

            train_idx = np.arange(0, train_end)
            val_idx = np.arange(val_start, val_end)
            folds.append((train_idx, val_idx))

        logger.info(f"Generated {len(folds)} expanding-window CV folds")
        return folds

    def split_indices_only(
        self, n: int
    ) -> Dict[str, np.ndarray]:
        """Return raw index arrays without requiring DataFrame input."""
        train_end = int(n * self.train_frac)
        val_end = int(n * (self.train_frac + self.val_frac))

        return {
            "train": np.arange(0, train_end),
            "val": np.arange(
                min(train_end + self.gap_periods, n), val_end
            ),
            "test": np.arange(
                min(val_end + self.gap_periods, n), n
            ),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_split(
        self, X: pd.DataFrame, y: pd.Series, idx: range
    ) -> Split:
        idx_arr = list(idx)
        if not idx_arr:
            empty_X = X.iloc[:0]
            empty_y = y.iloc[:0]
            ts = X.index[0] if len(X) > 0 else pd.Timestamp("1970-01-01")
            return Split(
                X=empty_X, y=empty_y,
                start=ts, end=ts,
                n_positive=0, n_total=0,
            )
        Xi = X.iloc[idx_arr]
        yi = y.iloc[idx_arr]
        return Split(
            X=Xi,
            y=yi,
            start=Xi.index[0],
            end=Xi.index[-1],
            n_positive=int(yi.sum()),
            n_total=len(yi),
        )

    def _log_split_summary(
        self, train: Split, val: Split, test: Split
    ) -> None:
        for name, sp in [("Train", train), ("Val", val), ("Test", test)]:
            logger.info(
                f"{name:5s}: {sp.n_total:7,} rows  "
                f"{sp.positive_rate:.2%} positive  "
                f"[{sp.start.date()} to {sp.end.date()}]"
            )
