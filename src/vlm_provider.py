"""VLM/LLM provider wrapper supporting live Gemini 2.5 Flash + deterministic local fallback."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from .media import heuristic_analyze_image
from .models import Detection, RawFrameInput
from .property_config import is_after_hours

try:
    from google import genai
    from google.genai import types

    HAS_GENAI = True
except Exception:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    HAS_GENAI = False


def get_effective_api_key(override_key: str | None = None) -> str | None:
    if override_key and override_key.strip():
        return override_key.strip()
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return env_key.strip() if env_key else None


def build_v2_prompt(frame: RawFrameInput, memory_summary: str) -> str:
    """Prompt v2: telemetry-fused + episodic memory context with strict JSON output."""
    t = frame.telemetry
    return (
        "You are SentinelDock, an autonomous drone security analyst AI.\n"
        "Analyze the attached aerial frame together with the synchronized drone telemetry and prior sighting memory.\n\n"
        f"TELEMETRY:\n"
        f"- Time: {t.timestamp} (after_hours={is_after_hours(t.timestamp)})\n"
        f"- Zone: {t.zone}\n"
        f"- Altitude: {t.altitude_m} m\n"
        f"- Battery: {t.battery_pct}%\n"
        f"- Camera Mode: {t.camera_mode}\n"
        f"- Scheduled Activity Window: {t.is_scheduled_window}\n"
        f"- Telemetry Missing: {t.telemetry_missing}\n\n"
        f"EPISODIC MEMORY (prior sightings today):\n{memory_summary or 'None yet.'}\n\n"
        "Return ONLY valid JSON with keys:\n"
        '{"description": str, "event_type": "normal|vehicle_entry|loitering|perimeter_breach|hazard|delivery|system", '
        '"risk_score": int_0_to_100, "recommendation": str, '
        '"detections": [{"label": str, "category": "vehicle|person|hazard|animal|equipment", '
        '"confidence": float_0_to_1, "behavior": str, "signature": str}]}'
    )


def _extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def analyze_frame_with_provider(
    frame: RawFrameInput,
    memory_summary: str,
    api_key: str | None = None,
    use_live_vlm: bool = False,
) -> tuple[dict[str, Any], str, float]:
    """Analyze a frame using Gemini 2.5 Flash (when enabled & keyed) or local telemetry-fused engine.

    Returns: (analysis_dict, analyzer_mode, elapsed_ms)
    """
    t0 = time.perf_counter()
    resolved_key = get_effective_api_key(api_key)

    if use_live_vlm and resolved_key and HAS_GENAI and (frame.image_bytes or frame.visual_caption_hint):
        try:
            client = genai.Client(api_key=resolved_key)
            prompt = build_v2_prompt(frame, memory_summary)
            contents: list[Any] = [prompt]
            if frame.image_bytes:
                contents.append(types.Part.from_bytes(data=frame.image_bytes, mime_type="image/jpeg"))
            elif frame.visual_caption_hint:
                contents.append(f"Visual scene description: {frame.visual_caption_hint}")

            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
            )
            parsed = _extract_json(resp.text or "")
            if parsed and "description" in parsed:
                elapsed = (time.perf_counter() - t0) * 1000
                return parsed, "gemini_vlm", round(elapsed, 2)
        except Exception:
            # Graceful fallback ensures reviewer demos never hard-crash on API quota/network errors.
            pass

    # Local analyzer path: use structured hints for simulated frames, or CV heuristics for uploads
    if frame.detections_hint or (frame.visual_caption_hint and not frame.image_bytes):
        detections = [d.to_dict() for d in frame.detections_hint]
        desc = frame.visual_caption_hint or f"Routine aerial scan of {frame.telemetry.zone}."
        mode = "telemetry_fused_local"
    elif frame.image_bytes:
        caption, dets = heuristic_analyze_image(frame.image_bytes, frame.telemetry.zone, frame.is_night)
        detections = [d.to_dict() for d in dets]
        desc = caption
        mode = "cv_heuristic"
    else:
        detections = []
        desc = frame.visual_caption_hint or f"Clear view over {frame.telemetry.zone}; no objects detected."
        mode = "telemetry_fused_local"

    elapsed = (time.perf_counter() - t0) * 1000
    return (
        {
            "description": desc,
            "detections": detections,
        },
        mode,
        round(elapsed, 2),
    )


def synthesize_qa_with_gemini(
    question: str,
    context_text: str,
    api_key: str | None = None,
) -> str | None:
    """Optional live Gemini synthesis for follow-up Q&A grounded strictly in retrieved frames."""
    resolved_key = get_effective_api_key(api_key)
    if not (resolved_key and HAS_GENAI):
        return None
    try:
        client = genai.Client(api_key=resolved_key)
        prompt = (
            "You are SentinelDock Security Analyst. Answer the user's question concisely (2-4 sentences) "
            "using ONLY the indexed drone frame records, alerts, and entity tracks below. "
            "Always cite frame IDs like [F-003] and timestamps. If data is absent, say so explicitly.\n\n"
            f"CONTEXT:\n{context_text}\n\nQUESTION: {question}"
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return (resp.text or "").strip() or None
    except Exception:
        return None


def coerce_detections(raw_dets: list[dict[str, Any]]) -> list[Detection]:
    result: list[Detection] = []
    for d in raw_dets:
        label = str(d.get("label", "object")).strip()
        category = str(d.get("category", "equipment")).strip().lower()
        if category not in {"vehicle", "person", "hazard", "animal", "equipment", "none"}:
            category = "equipment"
        sig = str(d.get("signature") or f"{category}:{re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')}")
        bbox = d.get("bbox_norm")
        bbox_tuple = tuple(bbox) if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else None
        result.append(
            Detection(
                label=label,
                category=category,  # type: ignore[arg-type]
                confidence=float(d.get("confidence", 0.75)),
                attributes=dict(d.get("attributes") or {}),
                bbox_norm=bbox_tuple,  # type: ignore[arg-type]
                signature=sig,
                behavior=str(d.get("behavior", "present")),
            )
        )
    return result
