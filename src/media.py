"""Video/image processing, OpenCV motion-gated keyframe extraction, and drone HUD rendering."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import Detection, ProcessedFrame, RawFrameInput, TelemetryPoint

try:
    import cv2

    HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    HAS_CV2 = False

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "frames"

SEVERITY_COLORS: dict[str, tuple[int, int, int]] = {
    "LOW": (52, 211, 153),
    "MEDIUM": (245, 158, 11),
    "HIGH": (249, 115, 22),
    "CRITICAL": (244, 63, 94),
    "INFO": (56, 189, 248),
}


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _create_procedural_aerial(zone: str, is_night: bool = False, width: int = 960, height: int = 540) -> Image.Image:
    """Fallback realistic-style top-down drone feed when a scene has no photo asset."""
    bg = (14, 21, 33) if is_night else (42, 54, 48)
    asphalt = (24, 30, 42) if is_night else (58, 63, 72)
    building = (34, 41, 56) if is_night else (105, 114, 126)
    line_col = (71, 85, 105) if is_night else (196, 203, 211)
    grass = (15, 28, 25) if is_night else (46, 78, 52)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Lawn / easement surround
    draw.rectangle((0, 0, width, height), fill=grass)
    # Main asphalt driveway & apron
    draw.rectangle((int(width * 0.28), 0, int(width * 0.72), height), fill=asphalt)
    draw.rectangle((int(width * 0.10), int(height * 0.25), int(width * 0.90), int(height * 0.75)), fill=asphalt)

    # Subtle lane markings
    for y in range(20, height, 48):
        draw.rectangle((width // 2 - 2, y, width // 2 + 2, y + 22), fill=line_col)

    # Garage / Warehouse footprints
    draw.rectangle((int(width * 0.04), int(height * 0.26), int(width * 0.28), int(height * 0.72)), fill=building, outline=line_col, width=2)
    draw.rectangle((int(width * 0.72), int(height * 0.24), int(width * 0.96), int(height * 0.74)), fill=building, outline=line_col, width=2)

    # Main gate line / North fence line
    if "Gate" in zone:
        draw.line([(int(width * 0.28), int(height * 0.24)), (int(width * 0.72), int(height * 0.24))], fill=(245, 158, 11), width=4)
    elif "Fence" in zone:
        draw.line([(0, int(height * 0.78)), (width, int(height * 0.78))], fill=(148, 163, 184), width=3)
        for x in range(0, width, 40):
            draw.ellipse((x - 3, int(height * 0.78) - 3, x + 3, int(height * 0.78) + 3), fill=(100, 116, 139))
    elif "Dock" in zone:
        cx, cy = width // 2, height // 2
        draw.ellipse((cx - 58, cy - 58, cx + 58, cy + 58), outline=(56, 189, 248), width=4)
        draw.text((cx - 8, cy - 12), "H", fill=(56, 189, 248), font=_load_font(26))

    # Subtle sensor grid & vignette feel
    for gx in range(0, width, 120):
        draw.line([(gx, 0), (gx, height)], fill=(255, 255, 255), width=1) if False else None
    noise_strength = 9 if is_night else 4
    arr = np.asarray(img, dtype=np.int16)
    rng = np.random.default_rng(abs(hash((zone, is_night))) % 2**32)
    arr = np.clip(arr + rng.integers(-noise_strength, noise_strength + 1, size=arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def render_frame_hud(
    frame: ProcessedFrame,
    raw_image_bytes: bytes | None = None,
    width: int = 960,
    height: int = 540,
) -> Image.Image:
    """Render an aerial frame with programmatic drone telemetry HUD, reticle, and detection boxes."""
    img: Image.Image | None = None
    if raw_image_bytes:
        try:
            img = Image.open(io.BytesIO(raw_image_bytes)).convert("RGB")
        except Exception:
            img = None
    elif frame.image_asset:
        asset_path = ASSETS_DIR / frame.image_asset
        if asset_path.exists():
            try:
                img = Image.open(asset_path).convert("RGB")
            except Exception:
                img = None

    if img is None:
        is_night = frame.camera_mode.upper() == "NIGHT"
        img = _create_procedural_aerial(frame.zone, is_night=is_night, width=width, height=height)
    else:
        img = img.resize((width, height), Image.Resampling.LANCZOS)

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_sm = _load_font(14)
    font_md = _load_font(16)

    # Top and bottom translucent telemetry bars
    draw.rectangle((0, 0, width, 40), fill=(7, 11, 20, 195))
    draw.rectangle((0, height - 36, width, height), fill=(7, 11, 20, 195))

    # Determine status color based on risk score
    if frame.risk_score >= 80:
        accent = (244, 63, 94, 255)
        status_txt = "CRITICAL"
    elif frame.risk_score >= 55:
        accent = (249, 115, 22, 255)
        status_txt = "ELEVATED"
    elif frame.risk_score >= 30:
        accent = (245, 158, 11, 255)
        status_txt = "WATCH"
    else:
        accent = (52, 211, 153, 255)
        status_txt = "NOMINAL"

    # Top bar info
    rec_col = (244, 63, 94, 255)
    draw.ellipse((14, 14, 26, 26), fill=rec_col)
    draw.text((34, 11), f"REC  {frame.frame_id}  |  {frame.timestamp}  |  ZONE: {frame.zone.upper()}", fill=(229, 231, 235, 255), font=font_md)

    badge_w = 132
    draw.rounded_rectangle((width - badge_w - 14, 7, width - 14, 33), radius=6, fill=accent)
    draw.text((width - badge_w + 4, 11), f"{status_txt} ({frame.risk_score})", fill=(11, 17, 32, 255), font=font_sm)

    # Center subtle crosshair
    cx, cy = width // 2, height // 2
    draw.line([(cx - 18, cy), (cx - 6, cy)], fill=(56, 189, 248, 130), width=1)
    draw.line([(cx + 6, cy), (cx + 18, cy)], fill=(56, 189, 248, 130), width=1)
    draw.line([(cx, cy - 18), (cx, cy - 6)], fill=(56, 189, 248, 130), width=1)
    draw.line([(cx, cy + 6), (cx, cy + 18)], fill=(56, 189, 248, 130), width=1)

    # Corner gimbal brackets
    b_len = 26
    b_col = (56, 189, 248, 170)
    for (x0, y0, sx, sy) in [
        (16, 52, 1, 1),
        (width - 16, 52, -1, 1),
        (16, height - 48, 1, -1),
        (width - 16, height - 48, -1, -1),
    ]:
        draw.line([(x0, y0), (x0 + sx * b_len, y0)], fill=b_col, width=2)
        draw.line([(x0, y0), (x0, y0 + sy * b_len)], fill=b_col, width=2)

    # Detection bounding boxes (with basic label-overlap avoidance)
    placed_label_rects: list[tuple[int, int, int, int]] = []
    for det in frame.detections:
        if not det.bbox_norm:
            continue
        x1 = int(det.bbox_norm[0] * width)
        y1 = int(det.bbox_norm[1] * height)
        x2 = int(det.bbox_norm[2] * width)
        y2 = int(det.bbox_norm[3] * height)
        if det.category == "hazard":
            box_col = (244, 63, 94, 240)
        elif det.category == "person" and frame.risk_score >= 55:
            box_col = (249, 115, 22, 240)
        elif det.category == "vehicle":
            box_col = (56, 189, 248, 240)
        else:
            box_col = (52, 211, 153, 240)

        draw.rectangle((x1, y1, x2, y2), outline=box_col, width=3)
        tag = f"{det.label}  {det.confidence:.0%}"
        try:
            tw = int(draw.textlength(tag, font=font_sm)) + 14
        except AttributeError:
            tw = max(110, len(tag) * 9 + 14)
        lx1 = x1
        lx2 = min(width - 8, x1 + tw)
        # Prefer above box; flip below box if it collides with an existing label or box top
        ty = max(44, y1 - 24)
        cand = (lx1, ty, lx2, ty + 22)
        collides = any(not (cand[2] < r[0] or cand[0] > r[2] or cand[3] < r[1] or cand[1] > r[3]) for r in placed_label_rects)
        if collides or (y1 - 24 < 44):
            ty = min(height - 60, y2 + 3)
            cand = (lx1, ty, lx2, ty + 22)
        placed_label_rects.append(cand)
        draw.rectangle(cand, fill=box_col)
        draw.text((lx1 + 6, ty + 3), tag, fill=(11, 17, 32, 255), font=font_sm)

    # Bottom telemetry bar
    alt_s = f"{frame.altitude_m:.1f}m" if frame.altitude_m is not None else "N/A"
    bat_s = f"{frame.battery_pct:.1f}%" if frame.battery_pct is not None else "DROPPED"
    tel_missing = bool(frame.telemetry.get("telemetry_missing", False))
    gps_s = "GPS: LOST" if tel_missing else "GPS: LOCK"
    draw.text(
        (14, height - 26),
        f"ALT: {alt_s}   BAT: {bat_s}   CAM: {frame.camera_mode}   {gps_s}   MOTION: {frame.motion_score:.2f}   ENGINE: {frame.analyzer_mode.upper()}",
        fill=(203, 213, 225, 255) if not tel_missing else (251, 113, 133, 255),
        font=font_sm,
    )

    combined = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return combined


def extract_video_keyframes(
    video_bytes: bytes,
    max_frames: int | None = None,
    motion_threshold: float = 0.06,
    base_zone: str = "Main Gate",
    start_time_hhmm: str = "00:00",
    camera_mode: str = "RGB",
) -> list[RawFrameInput]:
    """Extract frames from an uploaded MP4/MOV/AVI video using OpenCV frame-diff motion gating."""
    if not HAS_CV2:
        raise RuntimeError("OpenCV is required for video extraction.")

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(video_bytes)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(fps))  # inspect at ~1 FPS baseline
        prev_gray: np.ndarray | None = None
        selected: list[RawFrameInput] = []
        raw_idx = 0
        try:
            hh, mm = [int(x) for x in start_time_hhmm.split(":")[:2]]
        except Exception:
            hh, mm = 12, 0

        unlimited = max_frames is None or max_frames <= 0
        while cap.isOpened() and (unlimited or len(selected) < max_frames):
            ret, bgr = cap.read()
            if not ret:
                break
            if raw_idx % step != 0:
                raw_idx += 1
                continue

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (160, 90))
            if prev_gray is None:
                motion = 0.65
            else:
                diff = cv2.absdiff(gray_small, prev_gray)
                motion = float(np.mean(diff > 18)) * 3.0
                motion = min(1.0, motion)
            prev_gray = gray_small

            if len(selected) == 0 or motion >= motion_threshold or raw_idx % (step * 5) == 0:
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    elapsed = raw_idx / fps
                    total_sec = hh * 3600 + mm * 60 + int(elapsed)
                    ts = f"{(total_sec // 3600) % 24:02d}:{(total_sec % 3600) // 60:02d}:{total_sec % 60:02d}"
                    selected.append(
                        RawFrameInput(
                            frame_id=f"U-{len(selected) + 1:03d}",
                            frame_index=len(selected),
                            telemetry=TelemetryPoint(
                                timestamp=ts,
                                elapsed_sec=round(elapsed, 1),
                                zone=base_zone,
                                altitude_m=24.0,
                                heading_deg=180.0,
                                speed_mps=1.5,
                                battery_pct=max(18.0, 90.0 - len(selected) * 1.4),
                                camera_mode=camera_mode,
                            ),
                            visual_caption_hint=f"Uploaded video keyframe at {ts} (motion score {motion:.2f}).",
                            image_bytes=buf.tobytes(),
                            motion_score=round(motion, 3),
                            is_night=(camera_mode.upper() == "NIGHT"),
                        )
                    )
            raw_idx += 1
        cap.release()
    return selected


def heuristic_analyze_image(image_bytes: bytes, zone: str, is_night: bool = False) -> tuple[str, list[Detection]]:
    """Lightweight offline CV fallback analyzer for user-uploaded images when no VLM key is set."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    mean_rgb = arr.mean(axis=(0, 1))
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    brightness = (r + g + b) / 3.0

    # Simple color-ratio cues for smoke/orange glow or dominant blue vehicle
    orange_mask = (arr[:, :, 0] > 180) & (arr[:, :, 1] > 80) & (arr[:, :, 1] < 185) & (arr[:, :, 2] < 85)
    blue_mask = (arr[:, :, 2] > 115) & (arr[:, :, 2] > arr[:, :, 0] * 1.25)
    orange_frac = float(np.mean(orange_mask))
    blue_frac = float(np.mean(blue_mask))

    detections: list[Detection] = []
    notes: list[str] = []

    if orange_frac > 0.035:
        detections.append(
            Detection(
                label="possible flame/orange glow",
                category="hazard",
                confidence=round(min(0.88, 0.55 + orange_frac * 4), 2),
                attributes={"heuristic": "warm_pixel_cluster"},
                bbox_norm=(0.30, 0.25, 0.70, 0.70),
                signature="hazard:cv_orange_glow",
                behavior="burning",
            )
        )
        notes.append(f"warm flame/glow color cluster detected ({orange_frac:.1%} of frame)")

    if blue_frac > 0.08:
        detections.append(
            Detection(
                label="blue vehicle/object",
                category="vehicle",
                confidence=round(min(0.82, 0.50 + blue_frac * 2), 2),
                attributes={"color": "blue", "heuristic": "blue_chroma_region"},
                bbox_norm=(0.28, 0.34, 0.68, 0.70),
                signature="vehicle:uploaded_blue_object",
                behavior="present",
            )
        )
        notes.append(f"blue object region detected ({blue_frac:.1%} of frame)")

    if not notes:
        lighting = "low-light night scene" if (brightness < 75 or is_night) else "daylight scene"
        notes.append(f"uploaded {lighting} (avg luminance {brightness:.0f}/255); connect a Gemini API key for full VLM object captioning")

    caption = f"Offline CV scan at {zone}: " + "; ".join(notes) + "."
    return caption, detections


def get_sampling_mask(
    frames: list[RawFrameInput],
    mode: str = "motion_gated",
    motion_threshold: float = 0.22,
) -> tuple[list[RawFrameInput], list[RawFrameInput]]:
    """Split frames into (kept, skipped) using Fixed-FPS vs. Motion/Telemetry-Gated sampling."""
    if mode == "fixed_all":
        return list(frames), []

    kept: list[RawFrameInput] = []
    skipped: list[RawFrameInput] = []
    for idx, f in enumerate(frames):
        tel = f.telemetry
        critical_telemetry = (
            tel.telemetry_missing
            or (tel.battery_pct is not None and tel.battery_pct < 20.0)
            or (tel.altitude_m is not None and tel.altitude_m > 60.0)
        )
        is_anchor = idx == 0 or idx == len(frames) - 1
        if is_anchor or critical_telemetry or f.motion_score >= motion_threshold or f.image_bytes is not None:
            kept.append(f)
        else:
            skipped.append(f)
    return kept, skipped
