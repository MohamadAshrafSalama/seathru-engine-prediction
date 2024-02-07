"""Changepoint and structural break detection features.

Implements:
  - Two-sided CUSUM (cumulative sum control chart)
  - PELT (Pruned Exact Linear Time) segmentation via ruptures
  - Rolling z-score with configurable threshold

For each sensor column, produces scalar signals and binary alarm flags
that indicate when the sensor distribution has shifted.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class CUSUMDetector:
    """Two-sided CUSUM control chart for mean-shift detection.

    Parameters
    ----------
    threshold:
        Alarm threshold on the standardised CUSUM statistic.
    drift:
        Allowable drift parameter (slack value) in standard deviation units.
    reset_on_alarm:
        If True, reset CUSUM accumulators to zero after each alarm.
    warmup:
        Number of samples used to estimate baseline mean and std.
    """

    def __init__(
        self,
        threshold: float = 4.5,
        drift: float = 0.8,
        reset_on_alarm: bool = True,
        warmup: int = 180,
    ):
        self.threshold = threshold
        self.drift = drift
        self.reset_on_alarm = reset_on_alarm
        self.warmup = warmup

    def detect(
        self, series: pd.Series
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Run CUSUM on a univariate series.

        Returns
        -------
        cusum_pos, cusum_neg, alarms
            Three Series aligned to the input index.
        """
        values = series.fillna(method="ffill").values
        ref = values[: self.warmup]
        mu = np.nanmean(ref) if len(ref) > 0 else np.nanmean(values)
        sigma = np.nanstd(ref) if len(ref) > 0 else np.nanstd(values)
        if sigma < 1e-10:
            sigma = 1.0

        z = (values - mu) / sigma
        n = len(z)
        cp = np.zeros(n)
        cn = np.zeros(n)
        alarms = np.zeros(n, dtype=np.int8)

        for i in range(1, n):
            if np.isnan(z[i]):
                cp[i] = cp[i - 1]
                cn[i] = cn[i - 1]
                continue
            cp[i] = max(0.0, cp[i - 1] + z[i] - self.drift)
            cn[i] = max(0.0, cn[i - 1] - z[i] - self.drift)
            if cp[i] > self.threshold or cn[i] > self.threshold:
                alarms[i] = 1
                if self.reset_on_alarm:
                    cp[i] = 0.0
                    cn[i] = 0.0

        idx = series.index
        return (
            pd.Series(cp, index=idx, name=f"{series.name}_cusum_pos"),
            pd.Series(cn, index=idx, name=f"{series.name}_cusum_neg"),
            pd.Series(alarms, index=idx, name=f"{series.name}_cusum_alarm"),
        )


class PELTDetector:
    """PELT changepoint detection via the ruptures library.

    Parameters
    ----------
    model:
        Ruptures cost model: 'rbf', 'l1', 'l2', 'normal'.
    min_size:
        Minimum number of samples between two changepoints.
    jump:
        Sub-sampling step for speed.
    pen:
        Penalty value for the number of changepoints. Higher = fewer CPs.
    """

    def __init__(
        self,
        model: str = "rbf",
        min_size: int = 30,
        jump: int = 5,
        pen: float = 10.0,
    ):
        self.model = model
        self.min_size = min_size
        self.jump = jump
        self.pen = pen

    def detect(self, series: pd.Series) -> Tuple[List[int], pd.Series]:
        """Run PELT and return changepoint indices plus a density signal.

        Returns
        -------
        changepoints:
            List of sample indices where changepoints occur.
        cp_density:
            Binary Series with 1 at changepoint locations, 0 elsewhere.
        """
        try:
            import ruptures as rpt
        except ImportError:
            logger.warning(
                "ruptures not installed. PELT detection skipped. "
                "Install with: pip install ruptures"
            )
            return [], pd.Series(
                np.zeros(len(series)), index=series.index, dtype=np.int8
            )

        values = series.fillna(method="ffill").values.reshape(-1, 1)
        if len(values) < self.min_size * 2:
            return [], pd.Series(np.zeros(len(series)), index=series.index, dtype=np.int8)

        algo = rpt.Pelt(model=self.model, min_size=self.min_size, jump=self.jump)
        algo.fit(values)
        try:
            bkps = algo.predict(pen=self.pen)
        except Exception as exc:
            logger.debug(f"PELT prediction failed: {exc}")
            bkps = []

        # Remove the final index (ruptures convention) and clip to valid range
        changepoints = [b for b in bkps if 0 < b < len(series)]

        cp_density = np.zeros(len(series), dtype=np.int8)
        for cp in changepoints:
            cp_density[cp] = 1

        return changepoints, pd.Series(cp_density, index=series.index)


class ChangepointFeatureExtractor:
    """Extract changepoint features from all sensor columns.

    Parameters
    ----------
    cusum_threshold, cusum_drift, cusum_reset:
        Parameters forwarded to CUSUMDetector.
    pelt_model, pelt_min_size, pelt_jump, pelt_pen:
        Parameters forwarded to PELTDetector.
    zscore_window:
        Rolling window size (rows) for rolling z-score computation.
    zscore_threshold:
        Alarm threshold for the rolling z-score.
    cusum_alarm_window:
        Rolling sum window for computing alarm density features.
    """

    def __init__(
        self,
        cusum_threshold: float = 4.5,
        cusum_drift: float = 0.8,
        cusum_reset: bool = True,
        pelt_model: str = "rbf",
        pelt_min_size: int = 30,
        pelt_jump: int = 5,
        pelt_pen: float = 10.0,
        zscore_window: int = 360,
        zscore_threshold: float = 3.2,
        cusum_alarm_window: int = 8640,
    ):
        self.cusum = CUSUMDetector(
            threshold=cusum_threshold,
            drift=cusum_drift,
            reset_on_alarm=cusum_reset,
        )
        self.pelt = PELTDetector(
            model=pelt_model,
            min_size=pelt_min_size,
            jump=pelt_jump,
            pen=pelt_pen,
        )
        self.zscore_window = zscore_window
        self.zscore_threshold = zscore_threshold
        self.cusum_alarm_window = cusum_alarm_window

    def extract(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        use_pelt: bool = True,
    ) -> pd.DataFrame:
        """Extract changepoint features for all specified columns.

        Parameters
        ----------
        df:
            Input DataFrame.
        columns:
            Sensor columns to process. Defaults to all numeric.
        use_pelt:
            Whether to run PELT detection (slower but informative).
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        all_features: Dict[str, pd.Series] = {}

        for col in columns:
            series = df[col]

            # CUSUM
            cp, cn, calarms = self.cusum.detect(series)
            all_features[f"{col}_cusum_pos"] = cp
            all_features[f"{col}_cusum_neg"] = cn
            all_features[f"{col}_cusum_alarm"] = calarms
            all_features[f"{col}_cusum_alarm_density"] = calarms.rolling(
                self.cusum_alarm_window, min_periods=1
            ).mean()
            all_features[f"{col}_cusum_magnitude"] = cp + cn

            # PELT
            if use_pelt:
                _, cp_density = self.pelt.detect(series)
                all_features[f"{col}_pelt_cp"] = cp_density
                all_features[f"{col}_pelt_cp_density"] = cp_density.rolling(
                    self.cusum_alarm_window, min_periods=1
                ).mean()

            # Rolling z-score
            roll_mean = series.rolling(self.zscore_window, min_periods=1).mean()
            roll_std = series.rolling(self.zscore_window, min_periods=1).std().fillna(1.0)
            roll_std = roll_std.replace(0.0, 1.0)
            zscore = (series - roll_mean) / roll_std
            all_features[f"{col}_rolling_zscore"] = zscore
            all_features[f"{col}_rolling_zscore_alarm"] = (
                zscore.abs() > self.zscore_threshold
            ).astype(np.int8)

        result = pd.DataFrame(all_features, index=df.index)
        total_alarms = result[[c for c in result.columns if "alarm" in c]].sum().sum()
        logger.info(
            f"Changepoint features: {result.shape[1]} features, "
            f"{int(total_alarms)} total alarm activations"
        )
        return result
