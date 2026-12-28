"""Automated behavioral test suite for SentinelDock (normal, security, dynamic, edge cases)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments import (
    experiment_1_sampling_strategy,
    experiment_2_context_ablation,
    experiment_3_retrieval_benchmark,
)
from src.index_store import HybridFrameIndex
from src.models import Detection, RawFrameInput, TelemetryPoint
from src.pipeline import run_pipeline
from src.qa_agent import answer_followup_question
from src.scenarios import get_all_scenarios


def test_truck_logged_correctly():
    sc = get_all_scenarios()["after_hours_intrusion"]
    store = HybridFrameIndex(":memory:")
    res = run_pipeline(sc.scenario_id, sc.name, sc.frames, index_store=store)

    garage_frames = [f for f in res.frames if f.zone == "Garage" and "f150" in f.log_line.lower()]
    assert len(garage_frames) >= 1
    assert "12:01" in garage_frames[0].log_line
    assert "blue ford f150" in garage_frames[0].description.lower()


def test_repeat_blue_f150_detected_twice():
    sc = get_all_scenarios()["after_hours_intrusion"]
    res = run_pipeline(sc.scenario_id, sc.name, sc.frames)

    f150_tracks = [t for t in res.entity_tracks if "f150" in t.display_name.lower()]
    assert len(f150_tracks) == 1
    assert f150_tracks[0].visit_count == 2
    assert any(a.rule_name == "repeat_entity_reentry" for a in res.alerts)
    assert "2 times" in res.one_sentence_summary.lower()


def test_midnight_loitering_alert_raised_and_escalated():
    sc = get_all_scenarios()["after_hours_intrusion"]
    res = run_pipeline(sc.scenario_id, sc.name, sc.frames)

    loiter_alerts = [
        a for a in res.alerts if a.zone == "Main Gate" and a.timestamp.startswith("00:")
    ]
    assert len(loiter_alerts) >= 2
    assert any(a.severity == "CRITICAL" for a in loiter_alerts)
    assert any("sustained_loitering" in a.rule_name for a in loiter_alerts)
    # Fast-path alert should execute in well under 100 ms
    assert res.avg_fast_path_ms < 100.0


def test_false_positive_suppression_normal_day_shift():
    sc = get_all_scenarios()["normal_day_shift"]
    res = run_pipeline(sc.scenario_id, sc.name, sc.frames)

    # Zero real alerts on benign daytime delivery + exterior wildlife + single vehicle
    assert len(res.alerts) == 0
    assert len(res.suppressed_alerts) >= 1


def test_emergency_fire_and_low_battery_and_telemetry_dropout():
    sc = get_all_scenarios()["emergency_degraded"]
    res = run_pipeline(sc.scenario_id, sc.name, sc.frames)

    rules_fired = {a.rule_name for a in res.alerts}
    assert "life_safety_hazard" in rules_fired
    assert "telemetry_dropout" in rules_fired
    assert "low_battery_warning" in rules_fired
    assert "critical_battery_rth" in rules_fired


def test_dynamic_frame_injection_updates_index_and_alerts():
    sc = get_all_scenarios()["normal_day_shift"]
    dynamic_frame = RawFrameInput(
        frame_id="DYN-901",
        frame_index=99,
        telemetry=TelemetryPoint(
            timestamp="02:15:00",
            elapsed_sec=65000.0,
            zone="Main Gate",
            altitude_m=18.0,
            battery_pct=70.0,
            camera_mode="NIGHT",
        ),
        visual_caption_hint="Unexpected person loitering near main gate keypad at 02:15.",
        motion_score=0.75,
        detections_hint=[
            Detection(
                label="person in red jacket",
                category="person",
                confidence=0.93,
                attributes={"clothing": "red jacket"},
                signature="person:red_jacket",
                behavior="loitering",
            )
        ],
        is_night=True,
    )
    store = HybridFrameIndex(":memory:")
    res = run_pipeline(sc.scenario_id, sc.name, [*sc.frames, dynamic_frame], index_store=store)

    assert any(a.frame_id == "DYN-901" and a.severity == "HIGH" for a in res.alerts)
    hits = store.hybrid_search(sc.scenario_id, "red jacket intruder midnight", limit=3)
    assert hits and hits[0][0].frame_id == "DYN-901"


def test_hybrid_index_query_by_object_and_time():
    sc = get_all_scenarios()["after_hours_intrusion"]
    store = HybridFrameIndex(":memory:")
    run_pipeline(sc.scenario_id, sc.name, sc.frames, index_store=store)

    truck_hits = store.hybrid_search(sc.scenario_id, "show all truck events", object_category="vehicle")
    assert len(truck_hits) >= 3
    night_hits = store.hybrid_search(sc.scenario_id, "loitering", time_start="00:00:00", time_end="00:10:00")
    assert len(night_hits) >= 1
    assert all(f.timestamp.startswith("00:") for f, _ in night_hits)


def test_followup_qa_cites_frames():
    sc = get_all_scenarios()["after_hours_intrusion"]
    store = HybridFrameIndex(":memory:")
    res = run_pipeline(sc.scenario_id, sc.name, sc.frames, index_store=store)

    ans_objects = answer_followup_question(
        "What objects were in the video?",
        sc.scenario_id,
        store,
        res.frames,
        res.alerts,
        res.suppressed_alerts,
        res.entity_tracks,
    )
    assert "f150" in ans_objects.answer.lower()
    assert len(ans_objects.cited_frames) >= 1

    ans_repeat = answer_followup_question(
        "Did the blue truck return twice?",
        sc.scenario_id,
        store,
        res.frames,
        res.alerts,
        res.suppressed_alerts,
        res.entity_tracks,
    )
    assert "2" in ans_repeat.answer
    assert "F-008" in ans_repeat.cited_frames


def test_experiments_produce_valid_metrics():
    e1 = experiment_1_sampling_strategy()
    assert len(e1["results"]) == 4
    # Motion-gated default should reduce frames without missing any critical event
    default_row = [r for r in e1["results"] if "default" in r["strategy"]][0]
    assert default_row["reduction_pct"] > 0
    assert default_row["event_recall"] == 1.0

    e2 = experiment_2_context_ablation()
    naive_f1 = e2["results"][0]["f1"]
    agent_f1 = e2["results"][2]["f1"]
    assert agent_f1 > naive_f1

    e3 = experiment_3_retrieval_benchmark()
    kw_hit3 = e3["summary"][0]["hit_at_3"]
    hy_hit3 = e3["summary"][1]["hit_at_3"]
    assert hy_hit3 >= kw_hit3


def test_vlm_box2d_and_mime_and_error_visibility():
    from src.vlm_provider import analyze_frame_with_provider, coerce_detections, detect_image_mime

    assert detect_image_mime(b"\x89PNG\r\n\x1a\nxxxx") == "image/png"
    assert detect_image_mime(b"\xff\xd8\xff\xe0xxxx") == "image/jpeg"

    dets = coerce_detections(
        [
            {
                "label": "person in hoodie",
                "category": "person",
                "confidence": 0.91,
                "behavior": "running",
                "box_2d": [300, 400, 750, 550],  # ymin, xmin, ymax, xmax (0..1000)
            }
        ]
    )
    assert len(dets) == 1
    assert dets[0].bbox_norm == (0.4, 0.3, 0.55, 0.75)

    # Missing key with use_live_vlm=True must surface a clear error instead of silent fallback
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (20, 20, 25)).save(buf, format="JPEG")
    raw = RawFrameInput(
        frame_id="U-TEST",
        frame_index=0,
        telemetry=TelemetryPoint(timestamp="00:05:00", elapsed_sec=0.0, zone="Main Gate", camera_mode="NIGHT"),
        image_bytes=buf.getvalue(),
    )
    _, mode, _, err = analyze_frame_with_provider(raw, "", api_key=None, use_live_vlm=True)
    assert err is not None and "missing" in err.lower()
    assert mode == "cv_heuristic"

    # Pre-populated cache must return gemini_vlm without network calls
    from src.vlm_provider import make_vlm_cache_key

    cache = {
        make_vlm_cache_key(raw, "gemini-2.5-flash"): {
            "description": "Person running near white SUV at night.",
            "event_type": "loitering",
            "risk_score": 82,
            "recommendation": "Track subject and alert operator.",
            "detections": [
                {
                    "label": "person in hoodie",
                    "category": "person",
                    "confidence": 0.94,
                    "behavior": "running",
                    "box_2d": [450, 420, 820, 560],
                }
            ],
        }
    }
    res_cached, mode_cached, _, err_cached = analyze_frame_with_provider(
        raw, "", api_key="dummy-key", use_live_vlm=True, model_name="gemini-2.5-flash", vlm_cache=cache
    )
    assert err_cached is None
    assert mode_cached == "gemini_vlm"
    assert res_cached["risk_score"] == 82
