"""Threshold-based alerting with cooldown period management.

Alerts are written to a JSONL log file and optionally emitted to stdout.
A cooldown period prevents the same alert type from firing repeatedly
within a short window, reducing alert fatigue during sustained anomalies.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

SEVERITY_WARNING  = "warning"
SEVERITY_CRITICAL = "critical"


class AlertManager:
    """Emit and log threshold-based alerts with cooldown logic.

    Parameters
    ----------
    cooldown_hours:
        Minimum time between two alerts of the same type.
    alert_log_path:
        Path to JSONL file where alerts are persisted.
    channels:
        List of output channels. Currently supports 'log' (Python logger).
    """

    def __init__(
        self,
        cooldown_hours: float = 6.0,
        alert_log_path: str = "logs/alerts.jsonl",
        channels: Optional[List[str]] = None,
    ):
        self.cooldown_seconds = cooldown_hours * 3600
        self.alert_log_path = Path(alert_log_path)
        self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.channels = channels or ["log"]
        self._last_fired: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Alert dispatch
    # ------------------------------------------------------------------

    def alert(
        self,
        alert_type: str,
        severity: str,
        message: str,
        metadata: Optional[Dict] = None,
    ) -> bool:
        """Emit an alert if not in cooldown.

        Parameters
        ----------
        alert_type:
            Unique identifier for the alert class (e.g. 'drift_detected').
        severity:
            'warning' or 'critical'.
        message:
            Human-readable alert description.
        metadata:
            Additional key-value pairs to persist in the alert log.

        Returns
        -------
        True if the alert was emitted; False if suppressed by cooldown.
        """
        now = time.time()
        last = self._last_fired.get(alert_type, 0.0)
        if now - last < self.cooldown_seconds:
            remaining = (self.cooldown_seconds - (now - last)) / 3600
            logger.debug(
                f"Alert '{alert_type}' suppressed by cooldown "
                f"({remaining:.1f}h remaining)"
            )
            return False

        self._last_fired[alert_type] = now
        alert_record = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "alert_type": alert_type,
            "severity": severity,
            "message": message,
            "metadata": metadata or {},
        }

        self._dispatch(alert_record)
        self._write_to_log(alert_record)
        return True

    def check_drift_and_alert(
        self,
        drift_summary: Dict,
        psi_warning: float = 0.10,
        psi_critical: float = 0.20,
    ) -> Optional[str]:
        """Parse a drift summary dict and emit the appropriate alert.

        Parameters
        ----------
        drift_summary:
            Output from DriftDetector.is_drifted().
        psi_warning, psi_critical:
            PSI thresholds for warning vs critical severity.

        Returns
        -------
        Severity string emitted, or None if suppressed.
        """
        mean_psi = drift_summary.get("mean_psi", 0.0)
        frac = drift_summary.get("drift_feature_fraction", 0.0)
        top_feats = drift_summary.get("top_drifted_features", [])

        if mean_psi >= psi_critical:
            severity = SEVERITY_CRITICAL
        elif mean_psi >= psi_warning:
            severity = SEVERITY_WARNING
        else:
            return None

        message = (
            f"Feature distribution drift detected: mean_PSI={mean_psi:.3f}, "
            f"{frac:.1%} of features shifted. "
            f"Top drifted: {', '.join(top_feats[:5])}"
        )
        emitted = self.alert(
            alert_type="feature_drift",
            severity=severity,
            message=message,
            metadata=drift_summary,
        )
        return severity if emitted else None

    def check_prediction_quality(
        self,
        rolling_precision: float,
        rolling_miss_rate: float,
        precision_threshold: float = 0.80,
        miss_rate_threshold: float = 0.25,
    ) -> Optional[str]:
        """Alert when live prediction quality degrades.

        Parameters
        ----------
        rolling_precision:
            Precision computed over recent predictions with known outcomes.
        rolling_miss_rate:
            Fraction of actual failures missed over the same window.
        """
        issues = []
        if rolling_precision < precision_threshold:
            issues.append(f"precision={rolling_precision:.3f} < {precision_threshold:.2f}")
        if rolling_miss_rate > miss_rate_threshold:
            issues.append(f"miss_rate={rolling_miss_rate:.3f} > {miss_rate_threshold:.2f}")

        if not issues:
            return None

        severity = SEVERITY_CRITICAL if rolling_precision < 0.70 else SEVERITY_WARNING
        message = "Prediction quality degraded: " + "; ".join(issues)
        emitted = self.alert(
            alert_type="prediction_quality",
            severity=severity,
            message=message,
            metadata={
                "rolling_precision": rolling_precision,
                "rolling_miss_rate": rolling_miss_rate,
            },
        )
        return severity if emitted else None

    def get_recent_alerts(self, n: int = 20) -> List[Dict]:
        """Read the last n alert records from the JSONL log."""
        if not self.alert_log_path.exists():
            return []
        lines = self.alert_log_path.read_text().strip().splitlines()
        records = []
        for line in reversed(lines):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if len(records) >= n:
                break
        return list(reversed(records))

    # ------------------------------------------------------------------
    # Internal dispatch
    # ------------------------------------------------------------------

    def _dispatch(self, record: Dict) -> None:
        if "log" in self.channels:
            level = logging.CRITICAL if record["severity"] == SEVERITY_CRITICAL else logging.WARNING
            logger.log(level, f"[ALERT:{record['severity'].upper()}] {record['message']}")

    def _write_to_log(self, record: Dict) -> None:
        try:
            with open(self.alert_log_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as exc:
            logger.error(f"Failed to write alert to log: {exc}")
