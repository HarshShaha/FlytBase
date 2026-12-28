"""Fast Path: Deterministic real-time security & safety rule engine (<1 ms latency, zero LLM hallucination)."""

from __future__ import annotations

import time
from typing import Any

from .models import AlertRecord, Detection, TelemetryPoint
from .property_config import DEFAULT_RULES, is_after_hours


def evaluate_fast_path_rules(
    scenario_id: str,
    frame_id: str,
    telemetry: TelemetryPoint,
    detections: list[Detection],
    alert_counter_start: int = 1,
    rules: dict[str, Any] | None = None,
) -> tuple[list[AlertRecord], float]:
    """Immediately evaluate deterministic safety & security rules on incoming telemetry + detections."""
    t0 = time.perf_counter()
    cfg = {**DEFAULT_RULES, **(rules or {})}
    alerts: list[AlertRecord] = []
    idx = alert_counter_start

    def add_alert(
        severity: str,
        rule_name: str,
        title: str,
        message: str,
        recommendation: str,
        confidence: float = 0.99,
    ) -> None:
        nonlocal idx
        alerts.append(
            AlertRecord(
                alert_id=f"ALT-{idx:03d}",
                scenario_id=scenario_id,
                frame_id=frame_id,
                timestamp=telemetry.timestamp,
                zone=telemetry.zone,
                severity=severity,  # type: ignore[arg-type]
                source="FAST_PATH_RULE",
                rule_name=rule_name,
                title=title,
                message=message,
                recommendation=recommendation,
                confidence=confidence,
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                evidence_frame_ids=[frame_id],
            )
        )
        idx += 1

    # 1. Drone telemetry health & fault tolerance
    if telemetry.telemetry_missing:
        add_alert(
            severity="HIGH",
            rule_name="telemetry_dropout",
            title="Telemetry packet dropped",
            message=f"Video stream active at {telemetry.timestamp}, but GPS/altitude telemetry dropped.",
            recommendation="Hold station, switch to vision-only tracking, and alert operator of degraded link.",
            confidence=1.0,
        )

    if telemetry.battery_pct is not None:
        if telemetry.battery_pct < cfg["critical_battery_pct"]:
            add_alert(
                severity="CRITICAL",
                rule_name="critical_battery_rth",
                title="Critical drone battery — force RTH",
                message=f"Drone battery at {telemetry.battery_pct:.1f}% near {telemetry.zone}, {telemetry.timestamp}.",
                recommendation="Abort patrol immediately, execute Return-to-Home landing at Dock Pad, and dispatch backup unit if active alert persists.",
                confidence=1.0,
            )
        elif telemetry.battery_pct < cfg["low_battery_pct"]:
            add_alert(
                severity="HIGH",
                rule_name="low_battery_warning",
                title="Low drone battery reserve",
                message=f"Drone battery dropped to {telemetry.battery_pct:.1f}% at {telemetry.zone}, {telemetry.timestamp}.",
                recommendation="Complete current observation pass and schedule immediate dock recharge.",
                confidence=1.0,
            )

    if telemetry.altitude_m is not None and telemetry.altitude_m > cfg["max_safe_altitude_m"]:
        add_alert(
            severity="MEDIUM",
            rule_name="altitude_ceiling",
            title="Altitude ceiling exceeded",
            message=f"Altitude {telemetry.altitude_m:.1f}m exceeds {cfg['max_safe_altitude_m']}m limit.",
            recommendation="Descend to safe patrol envelope (20-40m AGL).",
            confidence=1.0,
        )

    # 2. Life-safety hazards (highest priority regardless of time of day)
    after_hours = is_after_hours(
        telemetry.timestamp,
        start_hour=cfg["after_hours_start"],
        end_hour=cfg["after_hours_end"],
    )
    for det in detections:
        if det.category == "hazard":
            add_alert(
                severity="CRITICAL",
                rule_name="life_safety_hazard",
                title=f"Hazard detected: {det.label}",
                message=f"{det.label.capitalize()} detected at {telemetry.zone}, {telemetry.timestamp}.",
                recommendation="Verify with thermal feed if available, trigger site fire alarm, notify emergency services, and keep drone clear of smoke plume.",
                confidence=det.confidence,
            )
        elif det.category == "person":
            if after_hours and det.behavior in {"crouching", "breaching", "climbing"}:
                add_alert(
                    severity="CRITICAL",
                    rule_name="perimeter_breach",
                    title=f"Perimeter breach at {telemetry.zone}",
                    message=f"Person {det.behavior} at {telemetry.zone}, {telemetry.timestamp}.",
                    recommendation="Activate spotlight/siren deterrence, maintain visual lock from 20m altitude, and dispatch security response immediately.",
                    confidence=det.confidence,
                )
            elif after_hours and telemetry.zone in {"Main Gate", "Garage", "Loading Bay", "North Fence"}:
                add_alert(
                    severity="HIGH",
                    rule_name="after_hours_person",
                    title=f"Person {det.behavior} at {telemetry.zone}",
                    message=f"Person {det.behavior} at {telemetry.zone}, {telemetry.timestamp[:5]}.",
                    recommendation="Keep drone hovering on subject, record high-res clip, notify on-call security if subject remains past 2 minutes.",
                    confidence=det.confidence,
                )
        elif det.category == "vehicle":
            if after_hours and not telemetry.is_scheduled_window:
                add_alert(
                    severity="HIGH",
                    rule_name="after_hours_vehicle",
                    title=f"Unauthorized after-hours vehicle at {telemetry.zone}",
                    message=f"{det.label.capitalize()} detected at {telemetry.zone}, {telemetry.timestamp}.",
                    recommendation="Capture license plate angle, log entry direction, and verify against after-hours access list.",
                    confidence=det.confidence,
                )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
    return alerts, elapsed_ms
