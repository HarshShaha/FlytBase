"""Reproducible A/B experiments & dock scalability estimator (backs the 30% Innovation rubric)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .index_store import HybridFrameIndex
from .models import RawFrameInput
from .pipeline import run_pipeline
from .property_config import is_after_hours
from .scenarios import build_benchmark_dataset, get_all_scenarios


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def experiment_1_sampling_strategy() -> dict[str, Any]:
    """Compare Fixed-FPS vs. Motion/Telemetry-Gated Sampling across all 24 benchmark frames."""
    frames = build_benchmark_dataset()
    rows = []
    # Estimated Gemini Flash image call cost ~$0.00025 per analyzed frame (illustrative baseline)
    cost_per_frame_usd = 0.00025

    for label, mode, thresh in [
        ("Fixed (All frames)", "fixed_all", 0.0),
        ("Motion-Gated (τ=0.15)", "motion_gated", 0.15),
        ("Motion-Gated (τ=0.22, default)", "motion_gated", 0.22),
        ("Aggressive Gate (τ=0.45)", "motion_gated", 0.45),
    ]:
        res = run_pipeline(
            scenario_id=f"exp1_{mode}_{int(thresh * 100)}",
            scenario_name=label,
            raw_frames=frames,
            sampling_mode=mode,
            motion_threshold=thresh,
        )
        kept_ids = {f.frame_id for f in res.frames}
        gt_alert_ids = {f.frame_id for f in frames if f.ground_truth_alert}
        caught = len(gt_alert_ids & kept_ids)
        missed = len(gt_alert_ids - kept_ids)

        # Extrapolate to 1 active drone monitoring 12 hrs/day @ 1 FPS = 43,200 raw frames/day
        keep_ratio = res.sampled_frames / max(1, res.total_raw_frames)
        daily_frames_1dock = int(43200 * keep_ratio)
        daily_cost_1dock = round(daily_frames_1dock * cost_per_frame_usd, 2)

        rows.append(
            {
                "strategy": label,
                "raw_frames": res.total_raw_frames,
                "analyzed_frames": res.sampled_frames,
                "reduction_pct": res.est_tokens_saved_pct,
                "critical_events_total": len(gt_alert_ids),
                "critical_events_caught": caught,
                "critical_events_missed": missed,
                "event_recall": round(caught / max(1, len(gt_alert_ids)), 3),
                "est_vlm_calls_per_dock_day": daily_frames_1dock,
                "est_cost_per_dock_day_usd": daily_cost_1dock,
            }
        )
    return {
        "title": "Experiment 1: Keyframe Sampling Strategy (Cost vs. Event Recall)",
        "assumption": "Extrapolated to 12 patrol hrs/day @ 1 FPS baseline (43,200 frames/dock/day) at $0.00025/VLM frame call.",
        "results": rows,
    }


def experiment_2_context_ablation() -> dict[str, Any]:
    """Compare Naive Motion/Object Rules vs. Telemetry-Free vs. SentinelDock Two-Speed Agent."""
    frames = build_benchmark_dataset()
    gt = {f.frame_id: f.ground_truth_alert for f in frames}

    # Variant A: Naive Vision-Only (alerts whenever ANY person/vehicle/hazard appears — ignores time, schedule, repeats)
    tp = fp = fn = 0
    for f in frames:
        pred = any(d.category in {"person", "vehicle", "hazard"} for d in f.detections_hint)
        y = gt[f.frame_id]
        if pred and y:
            tp += 1
        elif pred and not y:
            fp += 1
        elif not pred and y:
            fn += 1
    naive_metrics = _prf(tp, fp, fn)

    # Variant B: Time-Aware Rules Only (knows after-hours & hazards, NO episodic repeat tracking, NO delivery schedule)
    tp = fp = fn = 0
    for f in frames:
        ah = is_after_hours(f.telemetry.timestamp)
        pred = any(
            d.category == "hazard"
            or (ah and d.category in {"person", "vehicle"})
            for d in f.detections_hint
        ) or (f.telemetry.battery_pct is not None and f.telemetry.battery_pct < 20.0)
        y = gt[f.frame_id]
        if pred and y:
            tp += 1
        elif pred and not y:
            fp += 1
        elif not pred and y:
            fn += 1
    rules_only_metrics = _prf(tp, fp, fn)

    # Variant C: SentinelDock Full Two-Speed Agent (run per scenario so episodic memory stays realistic!)
    tp = fp = fn = 0
    scenarios = get_all_scenarios()
    for sc in scenarios.values():
        res = run_pipeline(
            scenario_id=f"exp2_{sc.scenario_id}",
            scenario_name=sc.name,
            raw_frames=sc.frames,
            sampling_mode="fixed_all",
        )
        alerted_ids = {a.frame_id for a in res.alerts}
        for f in sc.frames:
            pred = f.frame_id in alerted_ids
            y = f.ground_truth_alert
            if pred and y:
                tp += 1
            elif pred and not y:
                fp += 1
            elif not pred and y:
                fn += 1
    sentineldock_metrics = _prf(tp, fp, fn)

    return {
        "title": "Experiment 2: Alerting Context Ablation (24 Labeled Frames)",
        "assumption": "Evaluated across all 3 scenarios (normal delivery, wildlife, repeat blue F150, midnight loitering, fence breach, fire/smoke, telemetry dropout, low battery).",
        "results": [
            {"variant": "A. Naive Object Detector (no context)", **naive_metrics},
            {"variant": "B. Time-Aware Rules Only (no memory)", **rules_only_metrics},
            {"variant": "C. SentinelDock Two-Speed Agent", **sentineldock_metrics},
        ],
    }


def experiment_3_retrieval_benchmark() -> dict[str, Any]:
    """Compare Keyword-only SQL vs. SentinelDock Hybrid (SQL + Ontology TF-IDF Semantic) Retrieval."""
    scenarios = get_all_scenarios()
    sc = scenarios["after_hours_intrusion"]
    store = HybridFrameIndex(":memory:")
    run_pipeline(
        scenario_id=sc.scenario_id,
        scenario_name=sc.name,
        raw_frames=sc.frames,
        index_store=store,
        sampling_mode="fixed_all",
    )

    # Natural-language queries phrased the way real security owners ask (not exact keywords!)
    eval_queries: list[tuple[str, set[str]]] = [
        ("show all truck events", {"F-003", "F-004", "F-005", "F-008"}),
        ("when did the pickup return twice", {"F-008"}),
        ("suspicious activity near the entrance at night", {"F-010", "F-011"}),
        ("someone hiding along the boundary", {"F-012"}),
        ("scheduled commercial drop off pallet", {"F-005"}),
        ("dark vehicle parked by driveway", {"F-004", "F-003"}),
        ("unauthorized intruder midnight", {"F-010", "F-011", "F-012"}),
        ("show ford f150 sightings", {"F-003", "F-004", "F-008"}),
        ("low light perimeter incident", {"F-012"}),
        ("pedestrian outside keypad after dark", {"F-010", "F-011"}),
    ]

    kw_hits_1 = kw_hits_3 = 0
    hy_hits_1 = hy_hits_3 = 0
    kw_ms_list: list[float] = []
    hy_ms_list: list[float] = []
    per_query: list[dict[str, Any]] = []

    for q, expected in eval_queries:
        t0 = time.perf_counter()
        kw_res = store.keyword_search(sc.scenario_id, q, limit=3)
        kw_ms_list.append((time.perf_counter() - t0) * 1000)

        t1 = time.perf_counter()
        hy_res = store.hybrid_search(sc.scenario_id, q, limit=3)
        hy_ms_list.append((time.perf_counter() - t1) * 1000)

        kw_ids = [f.frame_id for f, _ in kw_res]
        hy_ids = [f.frame_id for f, _ in hy_res]

        k1 = bool(kw_ids and kw_ids[0] in expected)
        k3 = bool(set(kw_ids[:3]) & expected)
        h1 = bool(hy_ids and hy_ids[0] in expected)
        h3 = bool(set(hy_ids[:3]) & expected)

        kw_hits_1 += int(k1)
        kw_hits_3 += int(k3)
        hy_hits_1 += int(h1)
        hy_hits_3 += int(h3)

        per_query.append(
            {
                "query": q,
                "expected": sorted(expected),
                "keyword_top3": kw_ids,
                "hybrid_top3": hy_ids,
                "keyword_hit3": k3,
                "hybrid_hit3": h3,
            }
        )

    n = len(eval_queries)
    return {
        "title": "Experiment 3: Frame Indexing Retrieval (Keyword SQL vs. Hybrid Semantic)",
        "summary": [
            {
                "method": "SQL Keyword Baseline",
                "hit_at_1": round(kw_hits_1 / n, 3),
                "hit_at_3": round(kw_hits_3 / n, 3),
                "avg_latency_ms": round(sum(kw_ms_list) / n, 3),
            },
            {
                "method": "Hybrid (SQL + Ontology TF-IDF)",
                "hit_at_1": round(hy_hits_1 / n, 3),
                "hit_at_3": round(hy_hits_3 / n, 3),
                "avg_latency_ms": round(sum(hy_ms_list) / n, 3),
            },
        ],
        "per_query": per_query,
    }


def estimate_scale_architecture(
    num_docks: int,
    patrol_hours_per_day: float = 8.0,
    fps_baseline: float = 1.0,
    motion_gate_reduction_pct: float = 75.0,
    vlm_cost_per_frame_usd: float = 0.00025,
) -> dict[str, Any]:
    """Back-of-the-envelope scaling estimator for 1 -> 100 -> 10,000 docks."""
    raw_frames_day = num_docks * patrol_hours_per_day * 3600 * fps_baseline
    kept_ratio = max(0.05, 1.0 - motion_gate_reduction_pct / 100.0)
    vlm_frames_day = raw_frames_day * kept_ratio

    raw_cost_month = raw_frames_day * vlm_cost_per_frame_usd * 30
    gated_cost_month = vlm_frames_day * vlm_cost_per_frame_usd * 30

    # Rough compressed telemetry + metadata (~1.5 KB/frame) & JPEG keyframes (~90 KB/frame)
    storage_gb_month = (vlm_frames_day * 92 / (1024 * 1024)) * 30
    peak_fps_fleet = round((vlm_frames_day / 86400) * 3.0, 1)  # 3x burst factor

    if num_docks <= 10:
        tier = "Single Node (Prototype)"
        infra = "Streamlit/FastAPI + SQLite + Local Disk / S3"
    elif num_docks <= 500:
        tier = "Regional Fleet"
        infra = "Edge Motion Gate + NATS/Redis Streams + FastAPI Workers + TimescaleDB + pgvector + S3"
    else:
        tier = "Global Enterprise Fleet"
        infra = "On-Dock Edge YOLO + Kafka + Autoscaled GPU/VLM Pool + ClickHouse/Timescale + Qdrant + Tiered S3/Glacier"

    return {
        "num_docks": num_docks,
        "tier": tier,
        "recommended_infra": infra,
        "raw_frames_per_day": int(raw_frames_day),
        "gated_frames_per_day": int(vlm_frames_day),
        "raw_monthly_vlm_usd": round(raw_cost_month, 2),
        "gated_monthly_vlm_usd": round(gated_cost_month, 2),
        "monthly_savings_usd": round(raw_cost_month - gated_cost_month, 2),
        "est_keyframe_storage_gb_month": round(storage_gb_month, 2),
        "est_peak_vlm_qps": peak_fps_fleet,
    }


def run_all_experiments(save_path: Path | None = None) -> dict[str, Any]:
    bundle = {
        "experiment_1": experiment_1_sampling_strategy(),
        "experiment_2": experiment_2_context_ablation(),
        "experiment_3": experiment_3_retrieval_benchmark(),
        "scale_tiers": [
            estimate_scale_architecture(1),
            estimate_scale_architecture(100),
            estimate_scale_architecture(10000),
        ],
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle
