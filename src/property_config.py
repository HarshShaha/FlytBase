"""Fixed property geometry, security zones, and default rule thresholds."""

from __future__ import annotations

from typing import Any

# Simulated commercial compound (~120m x 90m) centered near a suburban industrial park.
PROPERTY_ORIGIN = (37.4220, -122.0841)

ZONES: dict[str, dict[str, Any]] = {
    "Dock Pad": {
        "x": 0.50,
        "y": 0.52,
        "rect": (0.43, 0.45, 0.57, 0.59),
        "color": "#38BDF8",
        "access_level": "controlled",
        "risk_multiplier": 1.0,
        "description": "Rooftop autonomous drone dock & charging pad.",
    },
    "Main Gate": {
        "x": 0.50,
        "y": 0.14,
        "rect": (0.34, 0.04, 0.66, 0.24),
        "color": "#F59E0B",
        "access_level": "perimeter",
        "risk_multiplier": 1.35,
        "description": "Primary vehicle & pedestrian entry gate with keypad.",
    },
    "Garage": {
        "x": 0.19,
        "y": 0.45,
        "rect": (0.05, 0.28, 0.34, 0.62),
        "color": "#A78BFA",
        "access_level": "restricted_after_hours",
        "risk_multiplier": 1.25,
        "description": "2-bay private garage and fleet parking apron.",
    },
    "Loading Bay": {
        "x": 0.81,
        "y": 0.48,
        "rect": (0.66, 0.28, 0.95, 0.68),
        "color": "#34D399",
        "access_level": "scheduled_commercial",
        "risk_multiplier": 1.05,
        "description": "Commercial delivery dock & utility dumpster enclosure.",
    },
    "North Fence": {
        "x": 0.50,
        "y": 0.86,
        "rect": (0.08, 0.74, 0.92, 0.96),
        "color": "#FB7185",
        "access_level": "high_security_perimeter",
        "risk_multiplier": 1.6,
        "description": "Back chain-link perimeter bordering wooded easement.",
    },
    "Unknown": {
        "x": 0.50,
        "y": 0.50,
        "rect": (0.40, 0.40, 0.60, 0.60),
        "color": "#94A3B8",
        "access_level": "perimeter",
        "risk_multiplier": 1.2,
        "description": "Fallback zone when GPS/telemetry dropout occurs.",
    },
}

DEFAULT_RULES: dict[str, Any] = {
    "after_hours_start": 22,  # 22:00
    "after_hours_end": 5,     # 05:00
    "loiter_dwell_sec": 120,  # 2 minutes
    "low_battery_pct": 20.0,
    "critical_battery_pct": 15.0,
    "max_safe_altitude_m": 60.0,
    "repeat_visit_threshold": 2,
    "motion_gate_threshold": 0.22,
}

# Domain synonym ontology used by the local hybrid semantic retriever so zero-API-key
# deployments still support natural-language queries beyond exact keyword matching.
QUERY_SYNONYMS: dict[str, list[str]] = {
    "truck": ["f150", "f-150", "pickup", "vehicle", "box truck", "delivery", "van", "ford"],
    "pickup": ["f150", "f-150", "truck", "ford", "blue vehicle"],
    "car": ["vehicle", "truck", "pickup", "sedan", "f150", "van"],
    "vehicle": ["truck", "pickup", "f150", "f-150", "van", "box truck", "delivery"],
    "person": ["individual", "human", "man", "worker", "intruder", "hoodie", "suspect", "pedestrian", "someone"],
    "someone": ["person", "intruder", "suspect", "individual", "hoodie", "crouching", "loitering"],
    "hiding": ["crouching", "shadow", "breach", "loitering", "perimeter"],
    "boundary": ["perimeter", "fence", "north fence", "chain-link", "woods", "breach"],
    "drop": ["delivery", "unloading", "pallet", "box truck", "loading bay"],
    "intruder": ["person", "loitering", "breach", "crouching", "backpack", "hoodie", "unauthorized", "suspicious"],
    "suspicious": ["loitering", "intruder", "breach", "crouching", "midnight", "after-hours", "unauthorized", "repeat"],
    "night": ["midnight", "after-hours", "00:", "01:", "02:", "03:", "23:", "dark", "low-light", "night vision"],
    "midnight": ["00:", "night", "after-hours", "loitering", "dark"],
    "fire": ["smoke", "flame", "glow", "hazard", "thermal", "burning", "dumpster", "electrical"],
    "smoke": ["fire", "hazard", "plume", "glow", "electrical", "dumpster", "emergency"],
    "emergency": ["fire", "smoke", "hazard", "critical", "battery", "rth", "breach"],
    "gate": ["main gate", "entrance", "entry", "keypad", "front"],
    "entrance": ["main gate", "gate", "entry", "keypad"],
    "fence": ["north fence", "perimeter", "boundary", "chain-link", "woods", "breach"],
    "perimeter": ["north fence", "fence", "boundary", "chain-link", "gate"],
    "garage": ["bay", "driveway", "parking", "apron"],
    "delivery": ["loading bay", "box truck", "pallet", "worker", "scheduled", "vest"],
    "battery": ["low battery", "rth", "return to home", "dock", "power", "critical"],
    "repeat": ["twice", "returned", "re-entry", "2nd visit", "multiple", "f150"],
    "twice": ["repeat", "returned", "2nd", "f150", "multiple"],
    "dark": ["night", "midnight", "after-hours", "low-light", "shadow", "dark hoodie", "dark clothing"],
    "activity": ["loitering", "breach", "crouching", "entering", "unloading", "incident"],
    "blue": ["blue ford", "f150", "pickup"],
}


def is_after_hours(timestamp: str, start_hour: int = 22, end_hour: int = 5) -> bool:
    """Return True if HH:MM(:SS) falls within the configured quiet/after-hours window."""
    try:
        hour = int(timestamp.split(":")[0])
    except (ValueError, IndexError, AttributeError):
        return False
    if start_hour > end_hour:
        return hour >= start_hour or hour < end_hour
    return start_hour <= hour < end_hour


def zone_to_latlon(zone: str) -> tuple[float, float]:
    """Convert a property zone name to simulated GPS coordinates."""
    info = ZONES.get(zone, ZONES["Dock Pad"])
    base_lat, base_lon = PROPERTY_ORIGIN
    lat = base_lat + (0.5 - info["y"]) * 0.0012
    lon = base_lon + (info["x"] - 0.5) * 0.0016
    return round(lat, 6), round(lon, 6)
