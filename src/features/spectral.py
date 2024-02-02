"""Spectral feature extraction using Welch PSD and peak detection.

For each sensor column and sliding window, computes:
  - Welch power spectral density
  - Dominant frequencies (via scipy.signal.find_peaks)
  - Spectral entropy
  - Band-power ratios across five frequency bands
  - Spectral centroid and bandwidth

Window overlap is 50 percent. Produces one row per window position,
indexed to the midpoint timestamp of that window.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import entropy as scipy_entropy

logger = logging.getLogger(__name__)

DEFAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "idle":      (0.000, 0.005),
    "low":       (0.005, 0.020),
    "mid":       (0.020, 0.060),
    "high":      (0.060, 0.120),
    "very_high": (0.120, 0.500),
}


class SpectralFeatureExtractor:
    """Extract frequency-domain features from telemetry using Welch's method.

    Parameters
    ----------
    fs:
        Sampling frequency in Hz. Default 0.1 Hz for 10-second intervals.
    nperseg:
        Length of each Welch segment in samples.
    noverlap:
        Overlap between consecutive Welch segments. Defaults to nperseg // 2.
    n_dominant:
        Number of dominant frequency peaks to record.
    peak_prominence:
        Minimum prominence (fraction of max PSD) for peak detection.
    frequency_bands:
        Dict of band name -> (f_low, f_high) in Hz.
    window_samples:
        Size of sliding window over which spectral features are computed.
    hop_samples:
        Step size between consecutive windows.
    """

    def __init__(
        self,
        fs: float = 0.1,
        nperseg: int = 360,
        noverlap: Optional[int] = None,
        n_dominant: int = 5,
        peak_prominence: float = 0.05,
        frequency_bands: Optional[Dict[str, Tuple[float, float]]] = None,
        window_samples: int = 720,
        hop_samples: int = 360,
    ):
        self.fs = fs
        self.nperseg = nperseg
        self.noverlap = noverlap if noverlap is not None else nperseg // 2
        self.n_dominant = n_dominant
        self.peak_prominence = peak_prominence
        self.frequency_bands = frequency_bands or DEFAULT_BANDS
        self.window_samples = window_samples
        self.hop_samples = hop_samples

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def extract(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Extract spectral features from all specified columns.

        Returns a DataFrame with one row per sliding window. The index
        is taken from the midpoint of each window.

        Parameters
        ----------
        df:
            Input time-series DataFrame with a DatetimeIndex.
        columns:
            Sensor columns to process. Defaults to all numeric.
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        all_dfs = []
        timestamps = self._compute_window_timestamps(df)

        for col in columns:
            col_features = self._extract_column_features(df[col].values, col)
            all_dfs.append(pd.DataFrame(col_features, index=timestamps))

        if not all_dfs:
            return pd.DataFrame()

        result = pd.concat(all_dfs, axis=1)
        logger.info(
            f"Spectral features: {result.shape[1]} features x {result.shape[0]} windows "
            f"for {len(columns)} sensors"
        )
        return result

    # ------------------------------------------------------------------
    # Per-column extraction
    # ------------------------------------------------------------------

    def _extract_column_features(
        self, values: np.ndarray, col: str
    ) -> Dict[str, List[float]]:
        n = len(values)
        feature_dict: Dict[str, List[float]] = {}
        for k in range(self.n_dominant):
            feature_dict[f"{col}_dominant_freq_{k}"] = []
            feature_dict[f"{col}_dominant_power_{k}"] = []
        feature_dict[f"{col}_spectral_entropy"] = []
        feature_dict[f"{col}_spectral_centroid"] = []
        feature_dict[f"{col}_spectral_bandwidth"] = []
        for band in self.frequency_bands:
            feature_dict[f"{col}_band_power_{band}"] = []

        for start in range(0, n - self.window_samples + 1, self.hop_samples):
            seg = values[start : start + self.window_samples]
            nan_frac = np.isnan(seg).mean()
            if nan_frac > 0.4:
                self._append_nans(feature_dict, col)
                continue

            seg = np.where(np.isnan(seg), np.nanmedian(seg), seg)
            freqs, psd = signal.welch(
                seg, fs=self.fs, nperseg=min(self.nperseg, len(seg)),
                noverlap=min(self.noverlap, len(seg) // 2),
            )

            total_power = psd.sum()
            if total_power < 1e-20:
                self._append_nans(feature_dict, col)
                continue

            psd_norm = psd / total_power

            # Dominant frequencies via peak detection
            prominence_threshold = self.peak_prominence * psd.max()
            peaks, props = signal.find_peaks(
                psd, prominence=prominence_threshold, distance=2
            )
            # Sort peaks by power descending
            if len(peaks) > 0:
                sorted_peaks = peaks[np.argsort(psd[peaks])[::-1]]
            else:
                sorted_peaks = np.array([], dtype=int)

            for k in range(self.n_dominant):
                if k < len(sorted_peaks):
                    idx = sorted_peaks[k]
                    feature_dict[f"{col}_dominant_freq_{k}"].append(float(freqs[idx]))
                    feature_dict[f"{col}_dominant_power_{k}"].append(float(psd[idx] / total_power))
                else:
                    feature_dict[f"{col}_dominant_freq_{k}"].append(0.0)
                    feature_dict[f"{col}_dominant_power_{k}"].append(0.0)

            # Spectral entropy
            ent = float(scipy_entropy(psd_norm + 1e-30))
            feature_dict[f"{col}_spectral_entropy"].append(ent)

            # Spectral centroid and bandwidth
            centroid = float(np.sum(freqs * psd_norm))
            bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd_norm) + 1e-30))
            feature_dict[f"{col}_spectral_centroid"].append(centroid)
            feature_dict[f"{col}_spectral_bandwidth"].append(bandwidth)

            # Band-power ratios
            for band_name, (f_lo, f_hi) in self.frequency_bands.items():
                mask = (freqs >= f_lo) & (freqs < f_hi)
                band_power = psd[mask].sum() / (total_power + 1e-30)
                feature_dict[f"{col}_band_power_{band_name}"].append(float(band_power))

        return feature_dict

    def _compute_window_timestamps(self, df: pd.DataFrame) -> pd.Index:
        n = len(df)
        window_starts = range(0, n - self.window_samples + 1, self.hop_samples)
        mid_indices = [s + self.window_samples // 2 for s in window_starts]
        if isinstance(df.index, pd.DatetimeIndex):
            return df.index[mid_indices]
        return pd.RangeIndex(len(list(window_starts)))

    def _append_nans(self, feature_dict: Dict, col: str) -> None:
        for key in feature_dict:
            if key.startswith(col + "_"):
                feature_dict[key].append(np.nan)
