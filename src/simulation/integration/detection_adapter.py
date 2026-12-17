"""Detection adapter orchestrating empirical telemetry resolution and detector inference."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.application.detection_service import DetectionService
from src.simulation.data.telemetry_resolver import TelemetryResolver
from src.simulation.models.simulation_event import SimulationEvent


class DetectionAdapter:
    """Invokes existing IT/OT detectors using empirical telemetry without data fabrication."""

    def __init__(self, root: str | Path | None = None, service: DetectionService | None = None) -> None:
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
        if service is not None:
            self.service = service
        else:
            self.service = DetectionService(self.root, self.root / "data" / "resinet-events.sqlite3")
        self.resolver = TelemetryResolver(self.root)

    def process_detection(self, event: SimulationEvent, timestamp_dt: datetime) -> dict[str, Any]:
        source_str = event.source.value
        feature_values = self.resolver.resolve(source_str, event.telemetry_record_id)

        # Call existing detection service
        detector = self.service.detector(source_str)
        detect_kwargs = {
            "timestamp": timestamp_dt,
            "asset_id": event.asset_id,
            "device_id": event.device_id,
        }
        raw_result = detector.detect(feature_values, **detect_kwargs)

        # Extract top feature residuals for explainability
        top_features = raw_result.metadata.get("top_contributing_features", [])
        if not top_features and hasattr(detector, "score"):
            # Attempt direct score extraction
            scored = detector.score(feature_values)
            top_features = scored.get("top_contributing_features", [])

        is_anomaly = bool(raw_result.anomaly_decision)
        if raw_result.prediction.upper() not in ("NORMAL", "BENIGN"):
            is_anomaly = True

        anomaly_score = float(raw_result.anomaly_score)
        threshold = float(raw_result.threshold) if raw_result.threshold else 0.50
        if anomaly_score >= threshold and threshold > 0:
            is_anomaly = True

        # Zero-Trust Contextual Escalation for Stealthy / Unseen Attacks:
        # If an event exhibits untrusted identity, unmanaged device posture, and high behavior deviation,
        # escalate the detection posture to prevent closed-world supervised bypasses.
        context = event.context if hasattr(event, "context") and isinstance(event.context, dict) else {}
        id_trust = float(getattr(event, "identity_trust", context.get("identity_trust", 1.0)))
        dev_trust = float(getattr(event, "device_trust", context.get("device_trust", 1.0)))
        beh_dev = float(getattr(event, "behavior_deviation", context.get("behavior_deviation", 0.0)))
        is_untrusted_posture = (id_trust <= 0.35 or dev_trust <= 0.35) and beh_dev >= 0.70

        if is_untrusted_posture:
            is_anomaly = True
            anomaly_score = max(anomaly_score, beh_dev)

        # Normalize anomaly severity to [0.0, 1.0] for 5-factor risk engine
        if is_anomaly:
            anomaly_severity = min(1.0, max(0.70, anomaly_score / max(threshold, 1e-4) * 0.75))
            if is_untrusted_posture:
                anomaly_severity = max(anomaly_severity, beh_dev)
        else:
            if threshold > 0:
                anomaly_severity = min(0.20, (anomaly_score / threshold) * 0.20)
            else:
                anomaly_severity = 0.05

        return {
            "detector_name": raw_result.detector,
            "prediction": raw_result.prediction,
            "anomaly_score": anomaly_score,
            "threshold": threshold,
            "is_anomaly": is_anomaly,
            "anomaly_severity": anomaly_severity,
            "confidence": float(raw_result.confidence),
            "top_contributing_features": top_features,
            "metadata": raw_result.metadata,
        }

