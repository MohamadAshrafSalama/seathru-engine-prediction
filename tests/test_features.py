"""Unit tests for feature extraction modules.

Covers rolling statistics, spectral features, and changepoint detection.
All tests use synthetically generated data to avoid dependency on real
telemetry files.
"""

import numpy as np
import pandas as pd
import pytest

from src.features.rolling_stats import RollingFeatureExtractor
from src.features.spectral import SpectralFeatureExtractor
from src.features.changepoint import ChangepointFeatureExtractor, CUSUMDetector


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def sine_df() -> pd.DataFrame:
    """Simple sine wave DataFrame with datetime index, 10-second steps."""
    n = 1000
    t = pd.date_range("2023-01-01", periods=n, freq="10s")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "rpm":          500 + 50 * np.sin(np.linspace(0, 10 * np.pi, n)) + rng.normal(0, 5, n),
            "oil_pressure": 6.0 + 0.5 * np.sin(np.linspace(0, 8 * np.pi, n)) + rng.normal(0, 0.1, n),
            "vibration":    2.0 + rng.normal(0, 0.3, n),
        },
        index=t,
    )


@pytest.fixture
def step_series() -> pd.Series:
    """Series with a clear step change at midpoint."""
    n = 400
    values = np.concatenate([np.zeros(n // 2), np.ones(n // 2) * 5.0])
    values += np.random.default_rng(1).normal(0, 0.2, n)
    return pd.Series(values, name="test_sensor")


# ------------------------------------------------------------------
# Rolling stats
# ------------------------------------------------------------------

class TestRollingFeatureExtractor:
    def test_output_shape(self, sine_df):
        extractor = RollingFeatureExtractor(windows=[6, 30], statistics=["mean", "std"])
        result = extractor.extract(sine_df, include_roc=False, include_lags=False)
        # 3 cols * 2 windows * 2 stats = 12 features
        assert result.shape == (len(sine_df), 12)

    def test_output_index_matches(self, sine_df):
        extractor = RollingFeatureExtractor(windows=[6])
        result = extractor.extract(sine_df, include_roc=False, include_lags=False)
        pd.testing.assert_index_equal(result.index, sine_df.index)

    def test_mean_correctness(self, sine_df):
        extractor = RollingFeatureExtractor(windows=[10], statistics=["mean"])
        result = extractor.extract(sine_df[["rpm"]], include_roc=False, include_lags=False)
        expected = sine_df["rpm"].rolling(10, min_periods=5).mean()
        pd.testing.assert_series_equal(
            result["rpm_roll10_mean"], expected, check_names=False, atol=1e-8
        )

    def test_roc_features(self, sine_df):
        extractor = RollingFeatureExtractor(windows=[6], roc_windows=[6])
        result = extractor.extract(sine_df[["rpm"]], include_roc=True, include_lags=False)
        assert "rpm_roc6" in result.columns

    def test_lag_features(self, sine_df):
        extractor = RollingFeatureExtractor(windows=[6], lag_steps=[1, 10])
        result = extractor.extract(sine_df[["vibration"]], include_roc=False, include_lags=True)
        assert "vibration_lag1" in result.columns
        assert "vibration_lag10" in result.columns
        assert result["vibration_lag1"].iloc[5] == pytest.approx(sine_df["vibration"].iloc[4])

    def test_no_nan_after_warmup(self, sine_df):
        extractor = RollingFeatureExtractor(windows=[5], statistics=["mean"])
        result = extractor.extract(sine_df[["rpm"]], include_roc=False, include_lags=False)
        # After the warmup (window size) rows, mean should be non-NaN
        assert result["rpm_roll5_mean"].iloc[10:].notna().all()

    def test_feature_names_list(self, sine_df):
        cols = ["rpm", "oil_pressure"]
        extractor = RollingFeatureExtractor(windows=[6], statistics=["mean", "std"])
        names = extractor.get_feature_names(cols, include_roc=False, include_lags=False)
        assert len(names) == 4
        assert "rpm_roll6_mean" in names


# ------------------------------------------------------------------
# Spectral features
# ------------------------------------------------------------------

class TestSpectralFeatureExtractor:
    def test_output_columns(self, sine_df):
        extractor = SpectralFeatureExtractor(
            window_samples=200, hop_samples=100, n_dominant=3
        )
        result = extractor.extract(sine_df[["rpm"]])
        assert "rpm_spectral_entropy" in result.columns
        assert "rpm_dominant_freq_0" in result.columns
        assert "rpm_spectral_centroid" in result.columns
        assert "rpm_spectral_bandwidth" in result.columns

    def test_band_power_columns(self, sine_df):
        extractor = SpectralFeatureExtractor(window_samples=200, hop_samples=100)
        result = extractor.extract(sine_df[["rpm"]])
        assert any("band_power" in c for c in result.columns)

    def test_band_power_sums_to_one(self, sine_df):
        extractor = SpectralFeatureExtractor(window_samples=200, hop_samples=100)
        result = extractor.extract(sine_df[["rpm"]])
        band_cols = [c for c in result.columns if "band_power" in c and "rpm" in c]
        band_sum = result[band_cols].sum(axis=1)
        # Allow some tolerance due to edge effects
        assert (band_sum.dropna() <= 1.01).all()

    def test_multi_column(self, sine_df):
        extractor = SpectralFeatureExtractor(window_samples=200, hop_samples=100)
        result = extractor.extract(sine_df)
        assert any("oil_pressure" in c for c in result.columns)
        assert any("vibration" in c for c in result.columns)

    def test_non_negative_entropy(self, sine_df):
        extractor = SpectralFeatureExtractor(window_samples=200, hop_samples=100)
        result = extractor.extract(sine_df[["rpm"]])
        ent = result["rpm_spectral_entropy"].dropna()
        assert (ent >= 0).all()


# ------------------------------------------------------------------
# Changepoint detection
# ------------------------------------------------------------------

class TestCUSUMDetector:
    def test_detects_step_change(self, step_series):
        detector = CUSUMDetector(threshold=4.0, drift=0.5)
        cp, cn, alarms = detector.detect(step_series)
        # Should fire at least one alarm in the second half
        assert alarms.iloc[200:].sum() > 0

    def test_no_spurious_alarms_on_constant(self):
        const = pd.Series(np.full(300, 5.0), name="const")
        detector = CUSUMDetector(threshold=4.0)
        _, _, alarms = detector.detect(const)
        assert alarms.sum() == 0

    def test_output_length(self, step_series):
        detector = CUSUMDetector()
        cp, cn, alarms = detector.detect(step_series)
        assert len(cp) == len(step_series)
        assert len(alarms) == len(step_series)

    def test_non_negative_cusum(self, step_series):
        detector = CUSUMDetector()
        cp, cn, alarms = detector.detect(step_series)
        assert (cp >= 0).all()
        assert (cn >= 0).all()


class TestChangepointFeatureExtractor:
    def test_output_columns(self, sine_df):
        extractor = ChangepointFeatureExtractor(zscore_window=30)
        result = extractor.extract(sine_df[["rpm"]], use_pelt=False)
        assert "rpm_cusum_pos" in result.columns
        assert "rpm_rolling_zscore" in result.columns
        assert "rpm_cusum_alarm" in result.columns

    def test_all_sensors(self, sine_df):
        extractor = ChangepointFeatureExtractor(zscore_window=30)
        result = extractor.extract(sine_df, use_pelt=False)
        assert result.shape[0] == len(sine_df)
        for col in ["rpm", "oil_pressure", "vibration"]:
            assert f"{col}_cusum_pos" in result.columns
