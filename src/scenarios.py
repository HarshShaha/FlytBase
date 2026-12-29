"""Realistic simulated drone telemetry + video frame scenarios for demo, tests, and experiments.

Each scenario contains:
- Both high-interest keyframe events (paired with photorealistic aerial images when available)
- Quiet patrol frames (so motion-gated vs. fixed-FPS sampling experiments are realistic!)
- Ground-truth labels (used strictly by the Evaluation & Experimentation harness, never read by the agent).
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Detection, RawFrameInput, TelemetryPoint
from .property_config import zone_to_latlon


@dataclass
class ScenarioSpec:
    scenario_id: str
    name: str
    tagline: str
    description: str
    frames: list[RawFrameInput]


def _pt(
    ts: str,
    sec: float,
    zone: str,
    alt: float | None = 28.0,
    heading: float = 180.0,
    speed: float = 2.4,
    bat: float = 86.0,
    mode: str = "RGB",
    gps_lock: bool = True,
    scheduled: bool = False,
    missing: bool = False,
) -> TelemetryPoint:
    lat, lon = (None, None) if missing else zone_to_latlon(zone)
    return TelemetryPoint(
        timestamp=ts,
        elapsed_sec=sec,
        zone="Unknown" if missing else zone,
        lat=lat,
        lon=lon,
        altitude_m=None if missing else alt,
        heading_deg=None if missing else heading,
        speed_mps=None if missing else speed,
        battery_pct=None if missing else bat,
        camera_mode=mode,
        gps_lock=gps_lock and not missing,
        link_quality=0.2 if missing else 0.96,
        is_scheduled_window=scheduled,
        telemetry_missing=missing,
    )


def build_after_hours_intrusion() -> ScenarioSpec:
    """Flagship scenario demonstrating repeat blue Ford F150, midnight loitering, and fence breach."""
    frames = [
        RawFrameInput(
            frame_id="F-001",
            frame_index=0,
            telemetry=_pt("11:58:00", 0, "Dock Pad", alt=22.0, speed=0.0, bat=94.0),
            visual_caption_hint="Clear daytime launch from rooftop dock pad. Empty driveway and quiet perimeter.",
            image_asset="dock_day_empty.png",
            motion_score=0.08,
            detections_hint=[],
            ground_truth_alert=False,
            ground_truth_label="routine_dock_check",
        ),
        RawFrameInput(
            frame_id="F-002",
            frame_index=1,
            telemetry=_pt("11:59:10", 70, "Main Gate", alt=26.0, speed=3.1, bat=92.0),
            visual_caption_hint="No vehicles or pedestrians at the open main gate; pavement empty.",
            image_asset="gate_day_empty.png",
            motion_score=0.06,
            detections_hint=[],
            ground_truth_alert=False,
            ground_truth_label="quiet_patrol",
        ),
        RawFrameInput(
            frame_id="F-003",
            frame_index=2,
            telemetry=_pt("12:00:15", 135, "Main Gate", alt=25.0, heading=165, speed=1.2, bat=90.0),
            visual_caption_hint="A blue Ford F150 pickup truck stops just inside the open black metal main gate.",
            image_asset="gate_day_pickup.png",
            motion_score=0.68,
            detections_hint=[
                Detection(
                    label="blue Ford F150",
                    category="vehicle",
                    confidence=0.94,
                    attributes={"color": "blue", "make": "Ford", "model": "F150", "type": "pickup"},
                    bbox_norm=(0.52, 0.58, 0.67, 0.88),
                    signature="vehicle:blue_ford_f150",
                    behavior="entering",
                )
            ],
            ground_truth_alert=False,
            ground_truth_label="vehicle_entry_day",
        ),
        RawFrameInput(
            frame_id="F-004",
            frame_index=3,
            telemetry=_pt("12:01:40", 220, "Garage", alt=24.0, heading=250, speed=0.8, bat=88.0),
            visual_caption_hint="The blue Ford F150 pickup truck is parked directly outside the closed 2-bay garage doors.",
            image_asset="garage_day_pickup.png",
            motion_score=0.45,
            detections_hint=[
                Detection(
                    label="blue Ford F150",
                    category="vehicle",
                    confidence=0.96,
                    attributes={"color": "blue", "make": "Ford", "model": "F150", "type": "pickup"},
                    bbox_norm=(0.39, 0.55, 0.57, 0.80),
                    signature="vehicle:blue_ford_f150",
                    behavior="parked",
                )
            ],
            ground_truth_alert=False,
            ground_truth_label="vehicle_parked_garage",
        ),
        RawFrameInput(
            frame_id="F-005",
            frame_index=4,
            telemetry=_pt("13:10:00", 4320, "Loading Bay", alt=27.0, heading=95, speed=2.0, bat=84.0, scheduled=True),
            visual_caption_hint="Scheduled white box delivery truck backed into loading bay; worker in high-vis yellow vest unloading pallet.",
            image_asset="loading_day_delivery.png",
            motion_score=0.52,
            detections_hint=[
                Detection(
                    label="white delivery box truck",
                    category="vehicle",
                    confidence=0.95,
                    attributes={"color": "white", "type": "box truck", "role": "scheduled_delivery"},
                    bbox_norm=(0.45, 0.29, 0.65, 0.53),
                    signature="vehicle:white_box_truck",
                    behavior="unloading",
                ),
                Detection(
                    label="worker in high-vis vest",
                    category="person",
                    confidence=0.91,
                    attributes={"clothing": "high-vis yellow vest", "role": "delivery_worker"},
                    bbox_norm=(0.43, 0.38, 0.46, 0.47),
                    signature="person:delivery_worker_vest",
                    behavior="unloading",
                ),
            ],
            ground_truth_alert=False,
            ground_truth_label="scheduled_delivery_benign",
        ),
        RawFrameInput(
            frame_id="F-006",
            frame_index=5,
            telemetry=_pt("14:05:00", 7620, "North Fence", alt=30.0, heading=0, speed=4.2, bat=81.0),
            visual_caption_hint="Daytime perimeter sweep along north chain-link fence. Trees calm, no activity.",
            image_asset="fence_day_empty.png",
            motion_score=0.05,
            detections_hint=[],
            ground_truth_alert=False,
            ground_truth_label="quiet_patrol",
        ),
        RawFrameInput(
            frame_id="F-007",
            frame_index=6,
            telemetry=_pt("14:06:15", 7695, "North Fence", alt=30.0, heading=5, speed=4.1, bat=80.0),
            visual_caption_hint="Static view of north perimeter fence and grassy easement; no movement.",
            image_asset="fence_day_empty.png",
            motion_score=0.04,
            detections_hint=[],
            ground_truth_alert=False,
            ground_truth_label="quiet_patrol",
        ),
        RawFrameInput(
            frame_id="F-008",
            frame_index=7,
            telemetry=_pt("17:22:00", 19440, "Main Gate", alt=26.0, heading=175, speed=1.4, bat=76.0),
            visual_caption_hint="Blue Ford F150 pickup truck returned and entered through the main gate a second time today.",
            image_asset="gate_day_pickup.png",
            motion_score=0.71,
            detections_hint=[
                Detection(
                    label="blue Ford F150",
                    category="vehicle",
                    confidence=0.95,
                    attributes={"color": "blue", "make": "Ford", "model": "F150", "type": "pickup"},
                    bbox_norm=(0.52, 0.58, 0.67, 0.88),
                    signature="vehicle:blue_ford_f150",
                    behavior="entering",
                )
            ],
            ground_truth_alert=True,
            ground_truth_severity="MEDIUM",
            ground_truth_label="repeat_vehicle_reentry",
        ),
        RawFrameInput(
            frame_id="F-009",
            frame_index=8,
            telemetry=_pt("23:18:00", 40800, "Garage", alt=25.0, heading=240, speed=1.8, bat=71.0, mode="NIGHT"),
            visual_caption_hint="Quiet night sweep of the garage apron. Doors closed, lights nominal.",
            image_asset="garage_night_empty.png",
            motion_score=0.07,
            detections_hint=[],
            ground_truth_alert=False,
            ground_truth_label="quiet_patrol_night",
            is_night=True,
        ),
        RawFrameInput(
            frame_id="F-010",
            frame_index=9,
            telemetry=_pt("00:01:00", 43380, "Main Gate", alt=20.0, heading=180, speed=0.4, bat=68.0, mode="NIGHT"),
            visual_caption_hint="Lone person in a dark hoodie standing beside the closed main gate keypad at midnight.",
            image_asset="gate_night_person.png",
            motion_score=0.48,
            detections_hint=[
                Detection(
                    label="person in dark hoodie",
                    category="person",
                    confidence=0.92,
                    attributes={"clothing": "dark hoodie", "time_context": "midnight"},
                    bbox_norm=(0.54, 0.43, 0.61, 0.74),
                    signature="person:dark_hoodie_gate",
                    behavior="loitering",
                )
            ],
            ground_truth_alert=True,
            ground_truth_severity="HIGH",
            ground_truth_label="midnight_gate_loitering",
            is_night=True,
        ),
        RawFrameInput(
            frame_id="F-011",
            frame_index=10,
            telemetry=_pt("00:04:15", 43575, "Main Gate", alt=18.0, heading=182, speed=0.2, bat=65.0, mode="NIGHT"),
            visual_caption_hint="Same person in dark hoodie still loitering at the main gate keypad after more than 3 minutes.",
            image_asset="gate_night_person.png",
            motion_score=0.39,
            detections_hint=[
                Detection(
                    label="person in dark hoodie",
                    category="person",
                    confidence=0.94,
                    attributes={"clothing": "dark hoodie", "dwell_note": "sustained >3 min"},
                    bbox_norm=(0.54, 0.43, 0.61, 0.74),
                    signature="person:dark_hoodie_gate",
                    behavior="loitering",
                )
            ],
            ground_truth_alert=True,
            ground_truth_severity="CRITICAL",
            ground_truth_label="sustained_midnight_loitering",
            is_night=True,
        ),
        RawFrameInput(
            frame_id="F-012",
            frame_index=11,
            telemetry=_pt("00:09:30", 43890, "North Fence", alt=19.0, heading=10, speed=3.5, bat=61.0, mode="NIGHT"),
            visual_caption_hint="Person in dark clothing with a backpack crouched beside the north chain-link perimeter fence in shadow.",
            image_asset="fence_night_breach.png",
            motion_score=0.66,
            detections_hint=[
                Detection(
                    label="person with backpack",
                    category="person",
                    confidence=0.89,
                    attributes={"clothing": "dark clothing", "item": "backpack"},
                    bbox_norm=(0.39, 0.55, 0.46, 0.72),
                    signature="person:dark_backpack_fence",
                    behavior="crouching",
                )
            ],
            ground_truth_alert=True,
            ground_truth_severity="CRITICAL",
            ground_truth_label="perimeter_fence_breach",
            is_night=True,
        ),
    ]
    return ScenarioSpec(
        scenario_id="after_hours_intrusion",
        name="After-Hours Intrusion & Repeat Vehicle",
        tagline="Flagship demo: blue F150 re-entry + midnight gate loitering + north fence breach",
        description=(
            "Full 24-hour patrol highlights combining daytime vehicle tracking (blue Ford F150 enters twice), "
            "a benign scheduled delivery (suppressed false positive), midnight loitering >3 min at Main Gate, "
            "and a crouching suspect along the North Fence perimeter."
        ),
        frames=frames,
    )


def build_normal_day_shift() -> ScenarioSpec:
    """Tests false-positive suppression during busy daytime operations."""
    frames = [
        RawFrameInput(
            frame_id="N-001",
            frame_index=0,
            telemetry=_pt("08:30:00", 0, "Dock Pad", alt=25.0, speed=0.0, bat=98.0),
            visual_caption_hint="Morning launch check over empty compound.",
            image_asset="dock_day_empty.png",
            motion_score=0.05,
            detections_hint=[],
            ground_truth_alert=False,
        ),
        RawFrameInput(
            frame_id="N-002",
            frame_index=1,
            telemetry=_pt("09:15:00", 2700, "Loading Bay", alt=26.0, bat=92.0, scheduled=True),
            visual_caption_hint="Scheduled white commercial delivery box truck arriving neatly at loading bay with vest worker.",
            image_asset="loading_day_delivery.png",
            motion_score=0.58,
            detections_hint=[
                Detection(
                    label="white delivery box truck",
                    category="vehicle",
                    confidence=0.96,
                    attributes={"color": "white", "type": "box truck", "role": "scheduled_delivery"},
                    bbox_norm=(0.45, 0.29, 0.65, 0.53),
                    signature="vehicle:white_box_truck",
                    behavior="unloading",
                ),
                Detection(
                    label="worker in high-vis vest",
                    category="person",
                    confidence=0.93,
                    attributes={"clothing": "high-vis yellow vest", "role": "delivery_worker"},
                    bbox_norm=(0.43, 0.38, 0.46, 0.47),
                    signature="person:delivery_worker_vest",
                    behavior="unloading",
                ),
            ],
            ground_truth_alert=False,
            ground_truth_label="scheduled_delivery",
        ),
        RawFrameInput(
            frame_id="N-003",
            frame_index=2,
            telemetry=_pt("10:02:00", 5520, "Main Gate", alt=28.0, bat=87.0),
            visual_caption_hint="Quiet mid-morning gate sweep; sunlight shadows drifting slightly.",
            image_asset="gate_day_empty.png",
            motion_score=0.09,
            detections_hint=[],
            ground_truth_alert=False,
        ),
        RawFrameInput(
            frame_id="N-004",
            frame_index=3,
            telemetry=_pt("11:40:00", 11400, "North Fence", alt=30.0, bat=83.0),
            visual_caption_hint="Clear north perimeter fence sweep; trees swaying gently in wind (no people or vehicles).",
            image_asset="fence_day_empty.png",
            motion_score=0.28,
            detections_hint=[],
            ground_truth_alert=False,
            ground_truth_label="benign_wind_motion",
        ),
        RawFrameInput(
            frame_id="N-005",
            frame_index=4,
            telemetry=_pt("12:00:00", 12600, "Garage", alt=25.0, bat=79.0),
            visual_caption_hint="Blue Ford F150 parked at garage during lunch shift (single scheduled visit).",
            image_asset="garage_day_pickup.png",
            motion_score=0.44,
            detections_hint=[
                Detection(
                    label="blue Ford F150",
                    category="vehicle",
                    confidence=0.95,
                    attributes={"color": "blue", "make": "Ford", "model": "F150"},
                    bbox_norm=(0.39, 0.55, 0.57, 0.80),
                    signature="vehicle:blue_ford_f150",
                    behavior="parked",
                )
            ],
            ground_truth_alert=False,
            ground_truth_label="single_authorized_vehicle",
        ),
        RawFrameInput(
            frame_id="N-006",
            frame_index=5,
            telemetry=_pt("13:15:00", 17100, "North Fence", alt=29.0, bat=74.0),
            visual_caption_hint="Routine afternoon check of north fence; clear visibility.",
            image_asset="fence_day_empty.png",
            motion_score=0.04,
            detections_hint=[],
            ground_truth_alert=False,
        ),
        RawFrameInput(
            frame_id="N-007",
            frame_index=6,
            telemetry=_pt("15:45:00", 26100, "Main Gate", alt=27.0, bat=69.0),
            visual_caption_hint="Clean asphalt driveway, gate secure, zero anomalies.",
            image_asset="gate_day_empty.png",
            motion_score=0.06,
            detections_hint=[],
            ground_truth_alert=False,
        ),
    ]
    return ScenarioSpec(
        scenario_id="normal_day_shift",
        name="Normal Day Shift (FP Suppression)",
        tagline="Scheduled deliveries, wildlife, and single-visit parking with zero alert fatigue",
        description=(
            "Stress-tests false-positive suppression: verifies the agent logs scheduled commercial "
            "deliveries, passing wildlife, and normal garage parking as informational context without "
            "spamming critical alarms."
        ),
        frames=frames,
    )


def build_emergency_degraded() -> ScenarioSpec:
    """Tests safety hazards (smoke/fire), telemetry dropout, and critical low-battery RTH."""
    frames = [
        RawFrameInput(
            frame_id="E-001",
            frame_index=0,
            telemetry=_pt("16:40:00", 0, "Loading Bay", alt=24.0, bat=38.0),
            visual_caption_hint="Late afternoon patrol above rear loading bay; calm air.",
            image_asset="loading_day_empty.png",
            motion_score=0.09,
            detections_hint=[],
            ground_truth_alert=False,
        ),
        RawFrameInput(
            frame_id="E-002",
            frame_index=1,
            telemetry=_pt("16:42:10", 130, "Loading Bay", alt=21.0, bat=34.0),
            visual_caption_hint="Grey-white smoke plume and small orange glow rising from utility enclosure behind loading bay.",
            image_asset="warehouse_smoke_emergency.png",
            motion_score=0.79,
            detections_hint=[
                Detection(
                    label="smoke plume and orange glow",
                    category="hazard",
                    confidence=0.93,
                    attributes={"hazard_type": "fire_or_smoke", "location": "utility enclosure"},
                    bbox_norm=(0.48, 0.01, 0.81, 0.56),
                    signature="hazard:smoke_loading_bay",
                    behavior="burning",
                )
            ],
            ground_truth_alert=True,
            ground_truth_severity="CRITICAL",
            ground_truth_label="smoke_fire_emergency",
        ),
        RawFrameInput(
            frame_id="E-003",
            frame_index=2,
            telemetry=_pt("16:43:00", 180, "Loading Bay", alt=22.0, bat=31.0, missing=True),
            visual_caption_hint="Video stream shows persistent smoke near loading bay, but GPS/altitude telemetry packet dropped.",
            image_asset="warehouse_smoke_emergency.png",
            motion_score=0.72,
            detections_hint=[
                Detection(
                    label="smoke plume",
                    category="hazard",
                    confidence=0.88,
                    attributes={"hazard_type": "fire_or_smoke"},
                    bbox_norm=(0.48, 0.01, 0.81, 0.56),
                    signature="hazard:smoke_loading_bay",
                    behavior="burning",
                )
            ],
            ground_truth_alert=True,
            ground_truth_severity="CRITICAL",
            ground_truth_label="smoke_with_telemetry_dropout",
        ),
        RawFrameInput(
            frame_id="E-004",
            frame_index=3,
            telemetry=_pt("16:44:20", 260, "North Fence", alt=26.0, bat=18.5),
            visual_caption_hint="Drone orbiting away from smoke plume; battery dropping below 20% safety reserve.",
            image_asset="fence_day_empty.png",
            motion_score=0.25,
            detections_hint=[],
            ground_truth_alert=True,
            ground_truth_severity="HIGH",
            ground_truth_label="low_battery_warning",
        ),
        RawFrameInput(
            frame_id="E-005",
            frame_index=4,
            telemetry=_pt("16:45:40", 340, "Dock Pad", alt=12.0, bat=13.2),
            visual_caption_hint="Critical battery (13.2%) approaching rooftop dock pad for forced Return-to-Home landing.",
            image_asset="dock_day_empty.png",
            motion_score=0.35,
            detections_hint=[],
            ground_truth_alert=True,
            ground_truth_severity="CRITICAL",
            ground_truth_label="critical_battery_rth",
        ),
    ]
    return ScenarioSpec(
        scenario_id="emergency_degraded",
        name="Emergency Fire & Degraded Telemetry",
        tagline="Smoke/fire hazard, dropped GPS telemetry resilience, and critical low-battery RTH",
        description=(
            "Demonstrates life-safety alerting and graceful fault tolerance: detects warehouse smoke/fire, "
            "survives a telemetry packet dropout without crashing, and triggers mandatory Return-to-Home "
            "recommendations on low/critical drone battery."
        ),
        frames=frames,
    )


def get_all_scenarios() -> dict[str, ScenarioSpec]:
    items = [
        build_after_hours_intrusion(),
        build_normal_day_shift(),
        build_emergency_degraded(),
    ]
    return {s.scenario_id: s for s in items}


def build_benchmark_dataset() -> list[RawFrameInput]:
    """24-frame labeled dataset across day/night/hazard/repeat/benign cases for Experiment 2."""
    all_frames: list[RawFrameInput] = []
    for scenario in get_all_scenarios().values():
        all_frames.extend(scenario.frames)
    return all_frames
