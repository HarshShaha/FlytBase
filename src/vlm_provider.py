"""VLM/LLM provider wrapper supporting live Gemini 2.5 Flash + deterministic local fallback."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any

from .media import ASSETS_DIR, heuristic_analyze_image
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

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
AVAILABLE_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]


def get_effective_api_key(override_key: str | None = None) -> str | None:
    if override_key and override_key.strip():
        return override_key.strip()
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return env_key.strip() if env_key else None


def detect_image_mime(data: bytes) -> str:
    """Detect image MIME type from header magic bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _resolve_frame_image_bytes(frame: RawFrameInput) -> bytes | None:
    if frame.image_bytes:
        return frame.image_bytes
    if frame.image_asset:
        asset_path = ASSETS_DIR / frame.image_asset
        if asset_path.exists():
            try:
                return asset_path.read_bytes()
            except OSError:
                return None
    return None


def make_vlm_cache_key(frame: RawFrameInput, model_name: str) -> str:
    img_bytes = _resolve_frame_image_bytes(frame)
    img_hash = hashlib.sha256(img_bytes).hexdigest()[:12] if img_bytes else "noimg"
    t = frame.telemetry
    return f"{model_name}|{frame.frame_id}|{img_hash}|{t.timestamp}|{t.zone}|{t.camera_mode}|{t.telemetry_missing}"


def build_v2_prompt(frame: RawFrameInput, memory_summary: str) -> str:
    """Prompt v2: telemetry-fused + episodic memory context with strict JSON output + bounding boxes."""
    t = frame.telemetry
    return (
        "You are SentinelDock, an autonomous drone & CCTV security analyst AI.\n"
        "Analyze the attached frame carefully together with the synchronized telemetry and prior sighting memory.\n"
        "Describe EVERY notable person, vehicle, action, clothing, lighting (day vs night/IR), and potential threat you actually see.\n\n"
        f"TELEMETRY:\n"
        f"- Time: {t.timestamp} (after_hours={is_after_hours(t.timestamp)})\n"
        f"- Zone: {t.zone}\n"
        f"- Altitude: {t.altitude_m} m\n"
        f"- Battery: {t.battery_pct}%\n"
        f"- Camera Mode: {t.camera_mode}\n"
        f"- Scheduled Activity Window: {t.is_scheduled_window}\n"
        f"- Telemetry Missing: {t.telemetry_missing}\n\n"
        f"EPISODIC MEMORY (prior sightings today):\n{memory_summary or 'None yet.'}\n\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "description": "1-2 vivid, factual sentences describing what is in the image and any risk",\n'
        '  "event_type": "normal | vehicle_entry | loitering | perimeter_breach | hazard | delivery | system",\n'
        '  "risk_score": 0,\n'
        '  "recommendation": "one concise actionable operator recommendation",\n'
        '  "detections": [\n'
        "    {\n"
        '      "label": "short specific label e.g. person in hoodie, white SUV, blue Ford F150",\n'
        '      "category": "vehicle | person | hazard | animal | equipment",\n'
        '      "confidence": 0.9,\n'
        '      "behavior": "running | walking | loitering | crouching | parked | entering | unloading | burning | present",\n'
        '      "signature": "category:stable_short_id",\n'
        '      "attributes": {"color": "...", "details": "..."},\n'
        '      "box_2d": [ymin, xmin, ymax, xmax]\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Where box_2d uses integer coordinates scaled 0 to 1000 relative to the image height and width."
    )


def _extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    # Strip optional markdown code fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def analyze_frame_with_provider(
    frame: RawFrameInput,
    memory_summary: str,
    api_key: str | None = None,
    use_live_vlm: bool = False,
    model_name: str = DEFAULT_GEMINI_MODEL,
    vlm_cache: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, float, str | None]:
    """Analyze a frame using Gemini VLM (when enabled & keyed) or local telemetry-fused engine.

    Returns: (analysis_dict, analyzer_mode, elapsed_ms, error_message)
    """
    t0 = time.perf_counter()
    resolved_key = get_effective_api_key(api_key)
    vlm_error: str | None = None

    if use_live_vlm:
        if not HAS_GENAI:
            vlm_error = "google-genai package is not installed."
        elif not resolved_key:
            vlm_error = "Gemini API key is missing."
        elif frame.image_bytes or frame.visual_caption_hint:
            cache_key = make_vlm_cache_key(frame, model_name)
            if vlm_cache is not None and cache_key in vlm_cache:
                cached = vlm_cache[cache_key]
                return cached, "gemini_vlm", 0.0, None

            try:
                client = genai.Client(api_key=resolved_key)
                prompt = build_v2_prompt(frame, memory_summary)
                contents: list[Any] = [prompt]
                img_bytes = _resolve_frame_image_bytes(frame)
                if img_bytes:
                    mime = detect_image_mime(img_bytes)
                    contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime))
                elif frame.visual_caption_hint:
                    contents.append(f"Visual scene description: {frame.visual_caption_hint}")

                cfg = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                )
                last_exc: Exception | None = None
                resp = None
                for attempt in range(2):
                    try:
                        resp = client.models.generate_content(
                            model=model_name,
                            contents=contents,
                            config=cfg,
                        )
                        last_exc = None
                        break
                    except Exception as exc:
                        last_exc = exc
                        err_str = str(exc)
                        is_transient = ("503" in err_str or "UNAVAILABLE" in err_str or "500" in err_str)
                        if is_transient and attempt == 0:
                            time.sleep(1.2)
                            continue
                        raise
                if last_exc is not None:
                    raise last_exc
                raw_text = (getattr(resp, "text", None) or "").strip()
                parsed = _extract_json(raw_text)
                if parsed and parsed.get("description"):
                    if vlm_cache is not None:
                        vlm_cache[cache_key] = parsed
                    elapsed = (time.perf_counter() - t0) * 1000
                    return parsed, "gemini_vlm", round(elapsed, 2), None
                preview = raw_text[:180].replace("\n", " ")
                vlm_error = f"{model_name} returned non-JSON or missing description: {preview!r}"
            except Exception as exc:
                vlm_error = f"{model_name} error ({type(exc).__name__}): {exc}"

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
        vlm_error,
    )


def synthesize_qa_with_gemini(
    question: str,
    context_text: str,
    api_key: str | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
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
            "Always cite frame IDs like [U-001] or [F-003] and timestamps. If data is absent, say so explicitly.\n\n"
            f"CONTEXT:\n{context_text}\n\nQUESTION: {question}"
        )
        resp = client.models.generate_content(model=model_name, contents=prompt)
        return (resp.text or "").strip() or None
    except Exception:
        return None


def _parse_bbox(d: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bbox = d.get("bbox_norm")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in bbox]
            if x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)
        except (TypeError, ValueError):
            pass

    box_2d = d.get("box_2d")
    if isinstance(box_2d, (list, tuple)) and len(box_2d) == 4:
        try:
            ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
            scale = 1000.0 if max(ymin, xmin, ymax, xmax) > 1.5 else 1.0
            x1 = max(0.0, min(1.0, xmin / scale))
            y1 = max(0.0, min(1.0, ymin / scale))
            x2 = max(0.0, min(1.0, xmax / scale))
            y2 = max(0.0, min(1.0, ymax / scale))
            if x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)
        except (TypeError, ValueError):
            pass
    return None


def coerce_detections(raw_dets: list[dict[str, Any]]) -> list[Detection]:
    result: list[Detection] = []
    for d in raw_dets:
        if not isinstance(d, dict):
            continue
        label = str(d.get("label", "object")).strip()
        category = str(d.get("category", "equipment")).strip().lower()
        if category not in {"vehicle", "person", "hazard", "animal", "equipment", "none"}:
            category = "equipment"
        sig = str(d.get("signature") or f"{category}:{re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')}")
        attrs = d.get("attributes")
        attrs_dict = {str(k): str(v) for k, v in attrs.items()} if isinstance(attrs, dict) else {}
        try:
            conf = max(0.0, min(1.0, float(d.get("confidence", 0.75))))
        except (TypeError, ValueError):
            conf = 0.75
        result.append(
            Detection(
                label=label,
                category=category,  # type: ignore[arg-type]
                confidence=conf,
                attributes=attrs_dict,
                bbox_norm=_parse_bbox(d),
                signature=sig,
                behavior=str(d.get("behavior", "present")).strip().lower(),
            )
        )
    return result
