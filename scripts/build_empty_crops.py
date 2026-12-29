"""Build 100% honest, vehicle-free empty patrol zone crops from the real compound photos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "frames"
MASTER = ASSETS / "gate_day_pickup.png"


def _crop_resize(img: Image.Image, box_norm: tuple[float, float, float, float], size=(1280, 720)) -> Image.Image:
    w, h = img.size
    box = (int(box_norm[0] * w), int(box_norm[1] * h), int(box_norm[2] * w), int(box_norm[3] * h))
    return img.crop(box).resize(size, Image.Resampling.LANCZOS)


def _night_grade(img: Image.Image, seed: int = 7) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    night = np.zeros_like(arr)
    night[:, :, 0] = lum * 0.22 + arr[:, :, 0] * 0.08
    night[:, :, 1] = lum * 0.30 + arr[:, :, 1] * 0.10
    night[:, :, 2] = lum * 0.44 + arr[:, :, 2] * 0.14
    rng = np.random.default_rng(seed)
    return Image.fromarray(np.clip(night + rng.normal(0, 4.0, size=night.shape), 0, 255).astype(np.uint8))


def main() -> None:
    master = Image.open(MASTER).convert("RGB")

    # 1. Empty rooftop drone dock pad (NO truck visible — F-150 sits at x=0.52..0.67, y=0.58..0.88)
    dock_empty = _crop_resize(master, (0.04, 0.02, 0.58, 0.46))
    dock_empty.save(ASSETS / "dock_day_empty.png", quality=92)

    # 2. Empty Main Gate keypad & driveway apron (stops cleanly at x=0.49 before F-150)
    gate_empty = _crop_resize(master, (0.00, 0.34, 0.49, 0.88))
    gate_empty.save(ASSETS / "gate_day_empty.png", quality=92)

    # 3. Empty North/East chain-link perimeter fence & trees (above F-150)
    fence_empty = _crop_resize(master, (0.61, 0.06, 1.00, 0.54))
    fence_empty.save(ASSETS / "fence_day_empty.png", quality=92)

    # 4. Empty Garage apron at night (strictly garage bays + asphalt, NO vehicles)
    garage_night = _night_grade(_crop_resize(master, (0.02, 0.08, 0.46, 0.54)), seed=19)
    garage_night.save(ASSETS / "garage_night_empty.png", quality=92)

    # 5. Empty Loading Bay concrete apron (stops at y=0.55 above F-150 roof)
    loading_empty = _crop_resize(master, (0.42, 0.06, 0.96, 0.55))
    loading_empty = ImageEnhance.Contrast(loading_empty).enhance(1.03)
    loading_empty.save(ASSETS / "loading_day_empty.png", quality=92)

    # 6. Also clean up stray F-150 edges peeking into the synthetic night/smoke fallback frames
    if (ASSETS / "gate_night_person.png").exists():
        # Note: Keep clean crops so no truck tailgate appears in bottom-right
        gate_src = _crop_resize(master, (0.04, 0.36, 0.49, 0.88))
        gn = _night_grade(gate_src, seed=11)
        gn.save(ASSETS / "gate_night_empty.png", quality=92)

    print("Built vehicle-free empty patrol zone crops successfully.")


if __name__ == "__main__":
    main()
