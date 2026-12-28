"""End-to-end SentinelDock pipeline orchestrator."""

from __future__ import annotations

from typing import Any

from .analyst_agent import (
    EpisodicMemory,
    build_executive_brief,
    build_one_sentence_summary,
    deliberative_reason_frame,
)
from .index_store import HybridFrameIndex
from .media import get_sampling_mask
from .models import AlertRecord, PipelineResult, ProcessedFrame, RawFrameInput
from .property_config import DEFAULT_RULES
from .rule_engine import evaluate_fast_path_rules
from .vlm_provider import analyze_frame_with_provider, coerce_detections


def run_pipeline(
    scenario_id: str,
    scenario_name: str,
    raw_frames: list[RawFrameInput],
    index_store: HybridFrameIndex | None = None,
    sampling_mode: str = "fixed_all",  # "fixed_all" | "motion_gated"
    motion_threshold: float = 0.22,
    api_key: str | None = None,
    use_live_vlm: bool = False,
    live_vlm_on_simulated: bool = False,
    model_name: str = "gemini-3.5-flash-lite",
    vlm_cache: dict[str, dict[str, Any]] | None = None,
    rules: dict[str, Any] | None = None,
) -> PipelineResult:
    """Execute full ingestion -> frame gate -> VLM/CV -> fast rules -> slow agent -> hybrid index."""
    cfg = {**DEFAULT_RULES, **(rules or {})}
    kept_frames, skipped_frames = get_sampling_mask(
        raw_frames,
        mode=sampling_mode,
        motion_threshold=motion_threshold,
    )

    memory = EpisodicMemory()
    processed_frames: list[ProcessedFrame] = []
    all_alerts: list[AlertRecord] = []
    all_suppressed: list[AlertRecord] = []
    fast_latencies: list[float] = []
    slow_latencies: list[float] = []
    analyzer_modes: set[str] = set()
    vlm_errors: list[str] = []
    quota_exhausted = False

    alert_counter = 1
    slow_counter = 1

    for raw in kept_frames:
        # 1. Perception / VLM stage — conserve API quota by calling live VLM only on real
        #    uploaded image/video bytes unless live_vlm_on_simulated is explicitly enabled.
        should_call_vlm = (
            use_live_vlm
            and not quota_exhausted
            and (raw.image_bytes is not None or live_vlm_on_simulated)
        )
        mem_brief = memory.context_brief()
        analysis, mode, _, vlm_err = analyze_frame_with_provider(
            frame=raw,
            memory_summary=mem_brief,
            api_key=api_key,
            use_live_vlm=should_call_vlm,
            model_name=model_name,
            vlm_cache=vlm_cache,
        )
        if vlm_err:
            vlm_errors.append(f"[{raw.frame_id}] {vlm_err}")
            if "429" in vlm_err or "RESOURCE_EXHAUSTED" in vlm_err:
                quota_exhausted = True  # stop hammering remaining frames in this batch
        analyzer_modes.add(mode)
        detections = coerce_detections(analysis.get("detections") or [])
        description = str(analysis.get("description") or raw.visual_caption_hint)

        # 2. Fast Path: immediate deterministic safety/security rule check
        fast_alerts, fast_ms = evaluate_fast_path_rules(
            scenario_id=scenario_id,
            frame_id=raw.frame_id,
            telemetry=raw.telemetry,
            detections=detections,
            alert_counter_start=alert_counter,
            rules=cfg,
        )
        alert_counter += len(fast_alerts)
        fast_latencies.append(fast_ms)

        # 3. Slow Path: stateful cross-frame agent reasoning + FP suppression + recommendations
        processed, slow_alerts, suppressed, slow_ms = deliberative_reason_frame(
            scenario_id=scenario_id,
            raw=raw,
            description=description,
            detections=detections,
            fast_alerts=fast_alerts,
            memory=memory,
            analyzer_mode=mode,
            alert_counter_start=slow_counter,
            rules=cfg,
            vlm_risk_score=analysis.get("risk_score") if mode == "gemini_vlm" else None,
            vlm_event_type=analysis.get("event_type") if mode == "gemini_vlm" else None,
            vlm_recommendation=analysis.get("recommendation") if mode == "gemini_vlm" else None,
        )
        slow_counter += len(slow_alerts) + len(suppressed)
        slow_latencies.append(slow_ms)

        processed_frames.append(processed)
        all_alerts.extend(fast_alerts)
        all_alerts.extend(slow_alerts)
        all_suppressed.extend(suppressed)

    tracks = memory.finalize()
    summary = build_one_sentence_summary(scenario_name, processed_frames, all_alerts, all_suppressed, tracks)
    brief = build_executive_brief(processed_frames, all_alerts, tracks)

    if index_store is not None:
        index_store.index_scenario(
            scenario_id=scenario_id,
            frames=processed_frames,
            alerts=all_alerts,
            suppressed=all_suppressed,
            tracks=tracks,
        )

    total_raw = max(1, len(raw_frames))
    tokens_saved_pct = round((len(skipped_frames) / total_raw) * 100, 1)
    primary_mode = "gemini_vlm" if "gemini_vlm" in analyzer_modes else (
        "cv_heuristic" if "cv_heuristic" in analyzer_modes else "telemetry_fused_local"
    )

    return PipelineResult(
        scenario_id=scenario_id,
        scenario_name=scenario_name,
        one_sentence_summary=summary,
        executive_brief=brief,
        frames=processed_frames,
        alerts=all_alerts,
        suppressed_alerts=all_suppressed,
        entity_tracks=tracks,
        total_raw_frames=len(raw_frames),
        sampled_frames=len(kept_frames),
        sampling_mode=sampling_mode,
        analyzer_mode=primary_mode,
        avg_fast_path_ms=round(sum(fast_latencies) / max(1, len(fast_latencies)), 3),
        avg_slow_path_ms=round(sum(slow_latencies) / max(1, len(slow_latencies)), 3),
        est_tokens_saved_pct=tokens_saved_pct,
        vlm_errors=vlm_errors,
    )
