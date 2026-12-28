"""Create consistent drone-camera zone views from the master aerial compound image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "frames"
MASTER = ASSETS / "gate_day_pickup.png"


def _crop_resize(img: Image.Image, box_norm: tuple[float, float, float, float], size=(1280, 720)) -> Image.Image:
    w, h = img.size
    box = (int(box_norm[0] * w), int(box_norm[1] * h), int(box_norm[2] * w), int(box_norm[3] * h))
    return img.crop(box).resize(size, Image.Resampling.LANCZOS)


def _night_grade(img: Image.Image, seed: int = 7) -> Image.Image:
    """Convert daytime aerial view into realistic low-light CCTV night vision with subtle sensor grain."""
    arr = np.asarray(img, dtype=np.float32)
    # Desaturate + cool moonlight shift + darker exposure
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    night = np.zeros_like(arr)
    night[:, :, 0] = lum * 0.22 + arr[:, :, 0] * 0.08
    night[:, :, 1] = lum * 0.30 + arr[:, :, 1] * 0.10
    night[:, :, 2] = lum * 0.44 + arr[:, :, 2] * 0.14

    # Slight contrast boost & vignette
    h, w = night.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt(((xx - w * 0.5) / (w * 0.65)) ** 2 + ((yy - h * 0.5) / (h * 0.65)) ** 2)
    vig = np.clip(1.08 - 0.45 * dist, 0.45, 1.0)[:, :, None]
    night = night * vig

    rng = np.random.default_rng(seed)
    grain = rng.normal(0, 4.5, size=night.shape)
    out = np.clip(night + grain, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _add_soft_glow(img: Image.Image, center_norm: tuple[float, float], radius_px: int, color: tuple[int, int, int], strength: float) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    cx, cy = int(center_norm[0] * base.width), int(center_norm[1] * base.height)
    for r in range(radius_px, 0, -max(1, radius_px // 18)):
        alpha = int(255 * strength * (1.0 - r / radius_px) ** 1.6)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*color, alpha))
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=14))
    return Image.alpha_composite(base, overlay).convert("RGB")


def _add_thermal_hotspot(img: Image.Image, pos_norm: tuple[float, float], scale: float = 1.0, crouch: bool = False) -> Image.Image:
    """Subtle IR/thermal-style detection signature overlay — crisp and authentic without cartoon shapes."""
    base = img.convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cx, cy = int(pos_norm[0] * base.width), int(pos_norm[1] * base.height)
    # Soft thermal halo (realistic night/FLIR cue blended gently over scene)
    rx = int(34 * scale)
    ry = int((38 if crouch else 64) * scale)
    for step in range(14, 0, -1):
        t = step / 14.0
        col = (255, int(215 - 140 * t), int(80 - 65 * t), int(26 * (1.0 - t * 0.65)))
        d.ellipse((cx - int(rx * t), cy - int(ry * t), cx + int(rx * t), cy + int(ry * t)), fill=col)
    # Subtle warm core (resembling human thermal bloom)
    core_y = cy + (int(8 * scale) if crouch else -int(10 * scale))
    d.ellipse((cx - int(11 * scale), core_y - int(12 * scale), cx + int(11 * scale), core_y + int(12 * scale)), fill=(255, 240, 175, 165))
    d.ellipse((cx - int(15 * scale), core_y + int(10 * scale), cx + int(15 * scale), core_y + int((30 if crouch else 44) * scale)), fill=(255, 130, 45, 140))
    ov = ov.filter(ImageFilter.GaussianBlur(radius=9))
    return Image.alpha_composite(base, ov).convert("RGB")


def main() -> None:
    if not MASTER.exists():
        raise FileNotFoundError(f"Master frame missing: {MASTER}")
    master = Image.open(MASTER).convert("RGB")

    # 1. Garage daytime crop (exact same compound left bays)
    garage = _crop_resize(master, (0.0, 0.08, 0.48, 0.60))
    garage = ImageEnhance.Contrast(garage).enhance(1.06)
    garage.save(ASSETS / "garage_day_pickup.png", quality=92)

    # 2. Loading bay daytime crop (exact same right commercial dock)
    loading = _crop_resize(master, (0.44, 0.10, 0.96, 0.62))
    loading = ImageEnhance.Sharpness(loading).enhance(1.08)
    loading.save(ASSETS / "loading_day_delivery.png", quality=92)

    # 3. Main gate at midnight with keypad floodlight & thermal IR person signature
    gate_crop = _crop_resize(master, (0.10, 0.36, 0.56, 0.92))
    gate_night = _night_grade(gate_crop, seed=11)
    gate_night = _add_soft_glow(gate_night, (0.47, 0.68), radius_px=200, color=(190, 215, 255), strength=0.32)
    gate_night = _add_thermal_hotspot(gate_night, (0.50, 0.57), scale=1.18, crouch=False)
    gate_night.save(ASSETS / "gate_night_person.png", quality=92)

    # 4. North perimeter fence at night with crouched thermal signature
    fence_crop = _crop_resize(master, (0.58, 0.12, 1.0, 0.58))
    fence_night = _night_grade(fence_crop, seed=29)
    fence_night = _add_soft_glow(fence_night, (0.50, 0.54), radius_px=150, color=(130, 175, 220), strength=0.18)
    fence_night = _add_thermal_hotspot(fence_night, (0.49, 0.56), scale=1.08, crouch=True)
    fence_night.save(ASSETS / "fence_night_breach.png", quality=92)

    # 5. Warehouse/loading bay emergency smoke plume & vivid orange enclosure glow
    smoke_base = _crop_resize(master, (0.42, 0.08, 0.96, 0.62))
    smoke_base = ImageEnhance.Brightness(smoke_base).enhance(0.76)
    # Warm fire glow at loading bay enclosure
    smoke_base = _add_soft_glow(smoke_base, (0.49, 0.55), radius_px=140, color=(255, 95, 18), strength=0.88)
    smoke_base = _add_soft_glow(smoke_base, (0.49, 0.55), radius_px=62, color=(255, 215, 95), strength=0.95)
    # Rising dense billowing smoke plume
    base_rgba = smoke_base.convert("RGBA")
    plume = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    pd = ImageDraw.Draw(plume)
    rng = np.random.default_rng(42)
    for i in range(42):
        t = i / 41.0
        cx = int(base_rgba.width * (0.49 + 0.10 * t + rng.uniform(-0.032, 0.032)))
        cy = int(base_rgba.height * (0.53 - 0.45 * t + rng.uniform(-0.02, 0.02)))
        rx = int(42 + 125 * t)
        ry = int(34 + 92 * t)
        shade = int(145 + 70 * t)
        alpha = int(155 * (1.0 - 0.35 * t))
        pd.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(shade, shade, shade + 8, alpha))
    plume = plume.filter(ImageFilter.GaussianBlur(radius=20))
    smoke_out = Image.alpha_composite(base_rgba, plume).convert("RGB")
    smoke_out.save(ASSETS / "warehouse_smoke_emergency.png", quality=92)

    print("Generated 5 consistent zone drone frames from master image.")


if __name__ == "__main__":
    main()
