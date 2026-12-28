"""Core data schemas for SentinelDock telemetry, frames, detections, alerts, and entity tracks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Severity = Literal["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
AlertSource = Literal["FAST_PATH_RULE", "SLOW_PATH_AGENT"]
EntityCategory = Literal["vehicle", "person", "hazard", "animal", "equipment", "none"]


@dataclass
class TelemetryPoint:
    """Synchronized drone telemetry snapshot attached to a frame."""

    timestamp: str  # HH:MM:SS or ISO-like display timestamp
    elapsed_sec: float
    zone: str
    lat: float | None = None
    lon: float | None = None
    altitude_m: float | None = None
    heading_deg: float | None = None
    speed_mps: float | None = None
    battery_pct: float | None = None
    camera_mode: str = "RGB"  # RGB | NIGHT | THERMAL
    gps_lock: bool = True
    link_quality: float = 1.0  # 0.0 to 1.0
    is_scheduled_window: bool = False  # e.g., expected daytime delivery slot
    telemetry_missing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Detection:
    """Object or anomaly detected in a single frame."""

    label: str  # e.g., "blue Ford F150", "person", "smoke plume"
    category: EntityCategory
    confidence: float
    attributes: dict[str, str] = field(default_factory=dict)  # color, make, clothing, action
    bbox_norm: tuple[float, float, float, float] | None = None  # x1, y1, x2, y2 normalized [0,1]
    signature: str = ""  # normalized entity key for cross-frame matching
    behavior: str = "present"  # entering | parked | passing | loitering | crouching | burning

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RawFrameInput:
    """Inbound video frame paired with its telemetry before agent processing."""

    frame_id: str
    frame_index: int
    telemetry: TelemetryPoint
    visual_caption_hint: str = ""  # Used for simulated frames or pre-captioning
    image_asset: str = ""  # Filename in assets/frames/ or empty for procedural render
    image_bytes: bytes | None = None  # Optional uploaded image/video frame bytes
    motion_score: float = 0.5  # 0.0 static -> 1.0 high motion/change
    detections_hint: list[Detection] = field(default_factory=list)
    ground_truth_alert: bool = False  # Used ONLY by evaluation/experiments
    ground_truth_severity: Severity | None = None
    ground_truth_label: str = ""
    is_night: bool = False


@dataclass
class ProcessedFrame:
    """Fully analyzed frame record stored in the hybrid frame-by-frame index."""

    scenario_id: str
    frame_id: str
    frame_index: int
    timestamp: str
    elapsed_sec: float
    zone: str
    altitude_m: float | None
    battery_pct: float | None
    camera_mode: str
    description: str
    log_line: str
    risk_score: int  # 0 - 100
    event_type: str  # normal | vehicle_entry | loitering | perimeter_breach | hazard | system | delivery
    detections: list[Detection] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    linked_entities: list[str] = field(default_factory=list)
    analyzer_mode: str = "telemetry_fused_local"  # gemini_vlm | telemetry_fused_local | cv_heuristic
    processing_ms: float = 0.0
    motion_score: float = 0.0
    image_asset: str = ""
    telemetry: dict[str, Any] = field(default_factory=dict)
    suppressed_false_positive: bool = False
    suppression_reason: str = ""
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["detections"] = [d.to_dict() for d in self.detections]
        return data


@dataclass
class AlertRecord:
    """Security or safety alert raised by either the fast-path rules or slow-path agent."""

    alert_id: str
    scenario_id: str
    frame_id: str
    timestamp: str
    zone: str
    severity: Severity
    source: AlertSource
    rule_name: str
    title: str
    message: str
    recommendation: str
    confidence: float
    latency_ms: float
    acknowledged: bool = False
    suppressed: bool = False
    suppression_note: str = ""
    evidence_frame_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EntityTrack:
    """Cross-frame episodic memory entry linking recurring objects/visitors."""

    entity_key: str
    display_name: str
    category: EntityCategory
    visit_count: int
    sighting_count: int
    first_seen: str
    last_seen: str
    zones_visited: list[str] = field(default_factory=list)
    frame_ids: list[str] = field(default_factory=list)
    max_dwell_sec: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineResult:
    """Complete output of running the SentinelDock pipeline on a scenario or upload."""

    scenario_id: str
    scenario_name: str
    one_sentence_summary: str
    executive_brief: str
    frames: list[ProcessedFrame]
    alerts: list[AlertRecord]
    suppressed_alerts: list[AlertRecord]
    entity_tracks: list[EntityTrack]
    total_raw_frames: int
    sampled_frames: int
    sampling_mode: str
    analyzer_mode: str
    avg_fast_path_ms: float
    avg_slow_path_ms: float
    est_tokens_saved_pct: float
    vlm_errors: list[str] = field(default_factory=list)
