"""Slow Path: Stateful deliberative analyst agent with cross-frame episodic memory."""

from __future__ import annotations

import time
from typing import Any

from .models import AlertRecord, Detection, EntityTrack, ProcessedFrame, RawFrameInput
from .property_config import DEFAULT_RULES, ZONES, is_after_hours


class EpisodicMemory:
    """Tracks entities, visit counts (gaps > 30 min = new visit), and loitering dwell times."""

    def __init__(self, new_visit_gap_sec: float = 1800.0) -> None:
        self.new_visit_gap_sec = new_visit_gap_sec
        self.tracks: dict[str, EntityTrack] = {}
        self._last_elapsed: dict[str, float] = {}
        self._visit_start_elapsed: dict[str, float] = {}

    def update(self, frame: RawFrameInput, det: Detection) -> tuple[EntityTrack, bool, float]:
        """Register a detection. Returns (track, is_new_visit, current_dwell_sec)."""
        key = det.signature or f"{det.category}:{det.label.lower()}"
        elapsed = frame.telemetry.elapsed_sec
        zone = frame.telemetry.zone

        if key not in self.tracks:
            track = EntityTrack(
                entity_key=key,
                display_name=det.label,
                category=det.category,
                visit_count=1,
                sighting_count=1,
                first_seen=frame.telemetry.timestamp,
                last_seen=frame.telemetry.timestamp,
                zones_visited=[zone],
                frame_ids=[frame.frame_id],
                max_dwell_sec=0.0,
            )
            self.tracks[key] = track
            self._last_elapsed[key] = elapsed
            self._visit_start_elapsed[key] = elapsed
            return track, False, 0.0

        track = self.tracks[key]
        gap = elapsed - self._last_elapsed.get(key, elapsed)
        is_new_visit = False
        if gap >= self.new_visit_gap_sec:
            track.visit_count += 1
            is_new_visit = True
            self._visit_start_elapsed[key] = elapsed
            dwell = 0.0
        else:
            dwell = max(0.0, elapsed - self._visit_start_elapsed.get(key, elapsed))
            track.max_dwell_sec = max(track.max_dwell_sec, dwell)

        track.sighting_count += 1
        track.last_seen = frame.telemetry.timestamp
        if zone not in track.zones_visited:
            track.zones_visited.append(zone)
        if frame.frame_id not in track.frame_ids:
            track.frame_ids.append(frame.frame_id)
        self._last_elapsed[key] = elapsed
        return track, is_new_visit, dwell

    def context_brief(self, max_items: int = 6) -> str:
        if not self.tracks:
            return "No prior entities seen yet."
        lines = []
        for t in list(self.tracks.values())[-max_items:]:
            lines.append(
                f"- {t.display_name} ({t.category}): {t.visit_count} visit(s), "
                f"{t.sighting_count} sighting(s), zones={','.join(t.zones_visited)}, "
                f"last={t.last_seen}, max_dwell={int(t.max_dwell_sec)}s"
            )
        return "\n".join(lines)

    def finalize(self) -> list[EntityTrack]:
        for t in self.tracks.values():
            parts = [f"{t.visit_count} visit(s) across {', '.join(t.zones_visited)}"]
            if t.max_dwell_sec >= 60:
                parts.append(f"peak dwell {t.max_dwell_sec / 60:.1f} min")
            t.notes = "; ".join(parts)
        return sorted(self.tracks.values(), key=lambda x: (-x.visit_count, -x.sighting_count, x.first_seen))


def _format_log_line(zone: str, ts: str, detections: list[Detection], description: str) -> str:
    short_ts = ts[:5] if len(ts) >= 5 else ts
    if detections:
        primary = detections[0]
        label = primary.label[0].upper() + primary.label[1:]
        action = "loitering at" if primary.behavior == "loitering" else (
            "crouching at" if primary.behavior == "crouching" else (
                "detected at" if primary.category == "hazard" else "spotted at"
            )
        )
        return f"{label} {action} {zone}, {short_ts}."
    return f"Routine check at {zone}, {short_ts}: {description}"


def deliberative_reason_frame(
    scenario_id: str,
    raw: RawFrameInput,
    description: str,
    detections: list[Detection],
    fast_alerts: list[AlertRecord],
    memory: EpisodicMemory,
    analyzer_mode: str,
    alert_counter_start: int = 1,
    rules: dict[str, Any] | None = None,
    vlm_risk_score: int | None = None,
    vlm_event_type: str | None = None,
    vlm_recommendation: str | None = None,
) -> tuple[ProcessedFrame, list[AlertRecord], list[AlertRecord], float]:
    """Run slow-path reasoning: link entities, detect repeat visits & dwell loitering, suppress FPs."""
    t0 = time.perf_counter()
    cfg = {**DEFAULT_RULES, **(rules or {})}
    tel = raw.telemetry
    after_hours = is_after_hours(tel.timestamp, cfg["after_hours_start"], cfg["after_hours_end"])

    slow_alerts: list[AlertRecord] = []
    suppressed: list[AlertRecord] = []
    linked_entities: list[str] = []
    tags: list[str] = [tel.zone.lower().replace(" ", "_"), tel.camera_mode.lower()]
    if after_hours:
        tags.append("after_hours")

    risk_score = 5
    event_type = "normal"
    suppressed_fp = False
    suppression_reason = ""
    recommendation = "Continue scheduled autonomous patrol."
    alert_idx = alert_counter_start

    # Context enrichment from episodic memory
    context_notes: list[str] = []
    for det in detections:
        tags.append(det.category)
        if det.behavior and det.behavior != "present":
            tags.append(det.behavior)
        for attr_val in det.attributes.values():
            tags.append(str(attr_val).lower())

        track, is_new_visit, dwell_sec = memory.update(raw, det)
        linked_entities.append(track.entity_key)

        # Benign false-positive suppression (scheduled deliveries & exterior wildlife)
        role = det.attributes.get("role", "")
        if det.category == "vehicle" and (tel.is_scheduled_window or role == "scheduled_delivery") and not after_hours:
            event_type = "delivery"
            risk_score = max(risk_score, 12)
            suppressed_fp = True
            suppression_reason = "Matched scheduled daytime delivery window at Loading Bay."
            recommendation = "Log arrival/departure automatically; no security dispatch needed."
            suppressed.append(
                AlertRecord(
                    alert_id=f"SUP-{alert_idx:03d}",
                    scenario_id=scenario_id,
                    frame_id=raw.frame_id,
                    timestamp=tel.timestamp,
                    zone=tel.zone,
                    severity="LOW",
                    source="SLOW_PATH_AGENT",
                    rule_name="scheduled_delivery_suppression",
                    title="Suppressed: daytime commercial vehicle",
                    message=f"{det.label} at {tel.zone}, {tel.timestamp} suppressed (scheduled delivery window).",
                    recommendation="No action required; kept in searchable delivery log.",
                    confidence=0.95,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                    suppressed=True,
                    suppression_note=suppression_reason,
                    evidence_frame_ids=[raw.frame_id],
                )
            )
            alert_idx += 1
            continue

        if det.category == "animal" and not after_hours:
            event_type = "normal"
            risk_score = max(risk_score, 10)
            suppressed_fp = True
            suppression_reason = "Non-human wildlife moving outside perimeter easement."
            recommendation = "Ignore alert; log wildlife pattern for perimeter maintenance."
            continue

        # Repeat vehicle / entity detection across the whole video
        if det.category == "vehicle":
            event_type = "vehicle_entry" if event_type == "normal" else event_type
            risk_score = max(risk_score, 22)
            if is_new_visit and track.visit_count >= cfg["repeat_visit_threshold"]:
                risk_score = max(risk_score, 60)
                context_notes.append(
                    f"Repeat sighting: {det.label} entered for visit #{track.visit_count} today "
                    f"(previously seen at {track.first_seen})."
                )
                recommendation = (
                    f"Flag {det.label} for operator review — {track.visit_count} visits recorded today "
                    f"across {', '.join(track.zones_visited)}."
                )
                slow_alerts.append(
                    AlertRecord(
                        alert_id=f"ALT-S{alert_idx:03d}",
                        scenario_id=scenario_id,
                        frame_id=raw.frame_id,
                        timestamp=tel.timestamp,
                        zone=tel.zone,
                        severity="MEDIUM",
                        source="SLOW_PATH_AGENT",
                        rule_name="repeat_entity_reentry",
                        title=f"Repeat visitor: {det.label} (visit #{track.visit_count})",
                        message=f"{det.label.capitalize()} returned to {tel.zone} at {tel.timestamp[:5]} (visit #{track.visit_count} today; first seen {track.first_seen[:5]}).",
                        recommendation=recommendation,
                        confidence=min(0.97, det.confidence + 0.02),
                        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                        evidence_frame_ids=list(track.frame_ids),
                    )
                )
                alert_idx += 1

        # Dwell-time escalation for loitering person
        if det.category == "person" and det.attributes.get("role") != "delivery_worker":
            if dwell_sec >= cfg["loiter_dwell_sec"] and after_hours:
                event_type = "loitering"
                risk_score = max(risk_score, 92)
                context_notes.append(
                    f"Sustained loitering confirmed: {dwell_sec / 60:.1f} min continuous dwell at {tel.zone}."
                )
                recommendation = (
                    "Escalate immediately to CRITICAL: trigger dock floodlight/audio warning, maintain visual tracking, "
                    "and contact local security/police with clipped frame evidence."
                )
                slow_alerts.append(
                    AlertRecord(
                        alert_id=f"ALT-S{alert_idx:03d}",
                        scenario_id=scenario_id,
                        frame_id=raw.frame_id,
                        timestamp=tel.timestamp,
                        zone=tel.zone,
                        severity="CRITICAL",
                        source="SLOW_PATH_AGENT",
                        rule_name="sustained_loitering_escalation",
                        title=f"Sustained loitering ({dwell_sec / 60:.1f} min) at {tel.zone}",
                        message=f"Same subject ({det.label}) remained at {tel.zone} for {dwell_sec / 60:.1f} minutes (since {track.first_seen[:5]}).",
                        recommendation=recommendation,
                        confidence=0.96,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                        evidence_frame_ids=list(track.frame_ids),
                    )
                )
                alert_idx += 1
            elif det.behavior == "crouching":
                event_type = "perimeter_breach"
                risk_score = max(risk_score, 95)
            elif after_hours:
                event_type = "loitering"
                risk_score = max(risk_score, 76)

        if det.category == "hazard":
            event_type = "hazard"
            risk_score = max(risk_score, 96)

    # Fold fast-path alert severity into risk score & recommendations
    for fa in fast_alerts:
        if fa.severity == "CRITICAL":
            risk_score = max(risk_score, 94)
            recommendation = fa.recommendation
            if event_type == "normal":
                event_type = "system" if "battery" in fa.rule_name else "hazard"
        elif fa.severity == "HIGH":
            risk_score = max(risk_score, 78)
            if risk_score < 90:
                recommendation = fa.recommendation
            if event_type == "normal":
                event_type = "system" if "telemetry" in fa.rule_name or "battery" in fa.rule_name else event_type
        elif fa.severity == "MEDIUM":
            risk_score = max(risk_score, 52)

    if tel.telemetry_missing:
        tags.append("telemetry_dropout")
        context_notes.append("Degraded telemetry detected — fell back to vision-only context.")

    # Blend live VLM judgment when provided (never lowers deterministic fast-path safety risk)
    if vlm_risk_score is not None:
        try:
            vr = max(0, min(100, int(vlm_risk_score)))
            if vr > risk_score:
                risk_score = vr
        except (TypeError, ValueError):
            pass
    if vlm_event_type and event_type == "normal":
        allowed_events = {"normal", "vehicle_entry", "loitering", "perimeter_breach", "hazard", "system", "delivery"}
        vt = str(vlm_event_type).strip().lower()
        if vt in allowed_events:
            event_type = vt
    if vlm_recommendation and str(vlm_recommendation).strip() and recommendation == "Continue scheduled autonomous patrol.":
        recommendation = str(vlm_recommendation).strip()

    zone_mult = float(ZONES.get(tel.zone, {}).get("risk_multiplier", 1.0))
    if risk_score >= 30:
        risk_score = min(100, int(risk_score * min(1.08, 0.92 + zone_mult * 0.08)))

    full_desc = description.strip()
    if context_notes:
        full_desc = f"{full_desc} " + " ".join(context_notes)

    log_line = _format_log_line(tel.zone, tel.timestamp, detections, full_desc)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)

    processed = ProcessedFrame(
        scenario_id=scenario_id,
        frame_id=raw.frame_id,
        frame_index=raw.frame_index,
        timestamp=tel.timestamp,
        elapsed_sec=tel.elapsed_sec,
        zone=tel.zone,
        altitude_m=tel.altitude_m,
        battery_pct=tel.battery_pct,
        camera_mode=tel.camera_mode,
        description=full_desc,
        log_line=log_line,
        risk_score=risk_score,
        event_type=event_type,
        detections=detections,
        tags=sorted(set(tags)),
        linked_entities=sorted(set(linked_entities)),
        analyzer_mode=analyzer_mode,
        processing_ms=elapsed_ms,
        motion_score=raw.motion_score,
        image_asset=raw.image_asset,
        telemetry=tel.to_dict(),
        suppressed_false_positive=suppressed_fp,
        suppression_reason=suppression_reason,
        recommendation=recommendation,
    )
    return processed, slow_alerts, suppressed, elapsed_ms


def build_one_sentence_summary(
    scenario_name: str,
    frames: list[ProcessedFrame],
    alerts: list[AlertRecord],
    suppressed: list[AlertRecord],
    tracks: list[EntityTrack],
) -> str:
    """Generate a crisp one-sentence AI summary capturing objects, repeats, and critical alerts."""
    if not frames:
        return f"{scenario_name} contains no analyzed frames."

    highlights: list[str] = []
    repeat_vehicles = [t for t in tracks if t.category == "vehicle" and t.visit_count >= 2]
    if repeat_vehicles:
        v = repeat_vehicles[0]
        highlights.append(f"a {v.display_name} entered {v.visit_count} times")

    hazards = [a for a in alerts if a.rule_name == "life_safety_hazard"]
    breaches = [a for a in alerts if a.rule_name == "perimeter_breach"]
    loiter = [a for a in alerts if "loiter" in a.rule_name or a.rule_name == "after_hours_person"]
    battery = [a for a in alerts if "battery" in a.rule_name]
    dropout = [a for a in alerts if a.rule_name == "telemetry_dropout"]

    if hazards:
        highlights.append(f"a critical smoke/fire hazard erupted at {hazards[0].zone} ({hazards[0].timestamp[:5]})")
    if loiter:
        highlights.append(f"an unauthorized person loitered at {loiter[0].zone} around {loiter[0].timestamp[:5]}")
    if breaches:
        highlights.append(f"a suspected perimeter breach occurred at {breaches[0].zone} ({breaches[0].timestamp[:5]})")
    if dropout:
        highlights.append("a telemetry dropout was handled gracefully")
    if battery:
        highlights.append("critical low battery triggered Return-to-Home")

    if not highlights:
        if suppressed:
            return (
                f"Across {len(frames)} indexed frames, the property stayed secure with zero real alerts "
                f"while suppressing {len(suppressed)} benign scheduled delivery event(s)."
            )
        return f"Across {len(frames)} indexed frames, routine patrols completed with all zones nominal and zero security incidents."

    crit_count = sum(1 for a in alerts if a.severity == "CRITICAL")
    joined = ", ".join(highlights[:-1]) + f", and {highlights[-1]}" if len(highlights) > 1 else highlights[0]
    tail = f", triggering {len(alerts)} alert(s) ({crit_count} critical)." if alerts else "."
    if suppressed:
        tail = tail[:-1] + f" while suppressing {len(suppressed)} benign false positive(s)."
    return f"Across {len(frames)} indexed frames, {joined}{tail}"


def build_executive_brief(
    frames: list[ProcessedFrame],
    alerts: list[AlertRecord],
    tracks: list[EntityTrack],
) -> str:
    zones_seen = sorted({f.zone for f in frames})
    high_or_crit = [a for a in alerts if a.severity in {"HIGH", "CRITICAL"}]
    return (
        f"Monitored {len(zones_seen)} zones ({', '.join(zones_seen)}), linked {len(tracks)} unique entity track(s), "
        f"and flagged {len(high_or_crit)} high-priority incident(s) requiring operator review."
    )
