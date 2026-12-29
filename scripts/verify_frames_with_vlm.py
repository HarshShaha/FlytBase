"""Export all 24 sample frames (raw + HUD) and optionally verify blind VLM recognition.

Usage:
    python scripts/verify_frames_with_vlm.py                  # export sample_frames/ + manifest only
    GEMINI_API_KEY=... python scripts/verify_frames_with_vlm.py --run-vlm  # blind VLM audit
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.media import ASSETS_DIR, render_frame_hud
from src.pipeline import run_pipeline
from src.scenarios import get_all_scenarios
from src.vlm_provider import DEFAULT_GEMINI_MODEL, detect_image_mime

OUT_DIR = ROOT / "sample_frames"


def _blind_vlm_check(img_bytes: bytes, model_name: str, api_key: str) -> dict[str, Any]:
    """Ask Gemini what is ACTUALLY in the image with ZERO caption hint or metadata bias."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = (
        "Look ONLY at the attached image. Do NOT guess. List what you actually see.\n"
        'Return JSON: {"description": str, "has_vehicle": bool, "has_person": bool, '
        '"has_smoke_or_fire": bool, "objects": [str]}'
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=[prompt, types.Part.from_bytes(data=img_bytes, mime_type=detect_image_mime(img_bytes))],
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
    )
    return json.loads((resp.text or "{}").strip())


def export_sample_frames(run_vlm: bool = False, model_name: str = DEFAULT_GEMINI_MODEL) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT_DIR / "raw_assets"
    raw_dir.mkdir(exist_ok=True)

    # Copy every raw base asset into sample_frames/raw_assets/
    for p in sorted(ASSETS_DIR.glob("*.png")):
        Image.open(p).convert("RGB").save(raw_dir / p.name, quality=92)

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    vlm_asset_results: dict[str, Any] = {}
    if run_vlm and api_key:
        for p in sorted(ASSETS_DIR.glob("*.png")):
            try:
                vlm_asset_results[p.name] = _blind_vlm_check(p.read_bytes(), model_name, api_key)
                print(f"[VLM] {p.name}: {vlm_asset_results[p.name].get('objects', [])}")
            except Exception as exc:
                vlm_asset_results[p.name] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"[VLM ERROR] {p.name}: {exc}")

    manifest: list[dict[str, Any]] = []
    readme_lines = [
        "# SentinelDock Sample Frames Index",
        "",
        "Organized export of all **24 scenario frames** (with telemetry HUD + bounding boxes) and raw base assets.",
        "",
        "| Scenario | Frame | Time | Zone | Mode | Raw Asset | Expected Objects | File |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for sc_id, sc in get_all_scenarios().items():
        sc_dir = OUT_DIR / sc_id
        sc_dir.mkdir(exist_ok=True)
        res = run_pipeline(sc_id, sc.name, sc.frames, sampling_mode="fixed_all")

        for raw_f, proc_f in zip(sc.frames, res.frames):
            fname = f"{proc_f.frame_id}_{proc_f.timestamp[:5].replace(':', '')}_{proc_f.zone.lower().replace(' ', '_')}.jpg"
            out_path = sc_dir / fname
            render_frame_hud(proc_f).save(out_path, quality=92)

            expected = [d.label for d in raw_f.detections_hint]
            asset = raw_f.image_asset or "<procedural>"
            entry: dict[str, Any] = {
                "scenario_id": sc_id,
                "frame_id": proc_f.frame_id,
                "timestamp": proc_f.timestamp,
                "zone": proc_f.zone,
                "camera_mode": proc_f.camera_mode,
                "image_asset": asset,
                "expected_objects": expected,
                "caption": raw_f.visual_caption_hint,
                "hud_file": str(out_path.relative_to(ROOT)).replace("\\", "/"),
            }
            if raw_f.image_asset in vlm_asset_results:
                entry["blind_vlm_result"] = vlm_asset_results[raw_f.image_asset]
            manifest.append(entry)

            exp_txt = ", ".join(expected) if expected else "*(empty / nominal)*"
            readme_lines.append(
                f"| `{sc_id}` | `{proc_f.frame_id}` | `{proc_f.timestamp}` | {proc_f.zone} | {proc_f.camera_mode} | `{asset}` | {exp_txt} | `{sc_id}/{fname}` |"
            )

    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"total_frames": len(manifest), "raw_assets": sorted(p.name for p in ASSETS_DIR.glob("*.png")), "frames": manifest, "blind_vlm_assets": vlm_asset_results}, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    print(f"Exported {len(manifest)} HUD frames + raw assets to {OUT_DIR}")
    return {"total": len(manifest), "vlm_checked": len(vlm_asset_results)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-vlm", action="store_true", help="Run blind Gemini VLM recognition audit on every raw asset.")
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    args = parser.parse_args()
    export_sample_frames(run_vlm=args.run_vlm, model_name=args.model)
