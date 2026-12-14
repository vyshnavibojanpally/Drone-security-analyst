"""Static configuration for the monitored property: zones, registered vehicles, rule thresholds.

Everything a site operator would tune lives here so the pipeline code stays generic.
"""
from __future__ import annotations

PROPERTY_NAME = "Ridgeview Logistics Yard (simulated)"
DRONE_ID = "DR-01"

# Zones are axis-aligned rectangles in local metres, dock at (0, 0).
# x grows east, y grows north. The simulator flies over these; the aligner maps
# the camera's ground footprint (drone position) to a zone.
ZONES: dict[str, dict] = {
    "MAIN_GATE":   {"label": "main gate",   "rect": (20, -60, 60, -40),  "perimeter": True,  "restricted": False},
    "DRIVEWAY":    {"label": "driveway",    "rect": (25, -40, 55, 10),   "perimeter": False, "restricted": False},
    "GARAGE":      {"label": "garage",      "rect": (-40, -10, 0, 20),   "perimeter": False, "restricted": False},
    "PARKING":     {"label": "parking lot", "rect": (55, -20, 110, 20),  "perimeter": False, "restricted": False},
    "WAREHOUSE":   {"label": "warehouse",   "rect": (60, 20, 120, 70),   "perimeter": False, "restricted": True},
    "BACKYARD":    {"label": "backyard",    "rect": (-60, 20, 40, 70),   "perimeter": False, "restricted": True},
    "PERIMETER_N": {"label": "north fence", "rect": (-70, 70, 130, 85),  "perimeter": True,  "restricted": True},
    "PERIMETER_E": {"label": "east fence",  "rect": (120, -60, 135, 85), "perimeter": True,  "restricted": True},
    "DOCK":        {"label": "drone dock",  "rect": (-10, -40, 10, -10), "perimeter": False, "restricted": False},
}

# Patrol waypoint order (zone centres are used as waypoints).
PATROL_ROUTE = ["MAIN_GATE", "DRIVEWAY", "PARKING", "WAREHOUSE", "PERIMETER_E",
                "PERIMETER_N", "BACKYARD", "GARAGE"]

# Vehicles the owner has registered: never alert on these.
REGISTERED_VEHICLES = [
    {"color": "white", "make": "Tesla", "model": "Model 3", "owner": "Site manager"},
    {"color": "grey", "make": "Toyota", "model": "Hilux", "owner": "Maintenance crew"},
]

# Rule thresholds
NIGHT_START_HOUR = 22          # 22:00
NIGHT_END_HOUR = 5             # 05:00
BUSINESS_START_HOUR = 7
BUSINESS_END_HOUR = 19
LOITER_SECONDS = 180           # person stationary in one zone for >= 3 min
REPEAT_VISIT_COUNT = 2         # unregistered vehicle entering >= 2 times in 24 h
VISIT_GAP_SECONDS = 20 * 60    # sightings further apart than this are separate visits
PERSON_LINK_SECONDS = 10 * 60  # a person seen again within 10 min in same/adjacent zone = same person
ALERT_COOLDOWN_SECONDS = 10 * 60

LOW_BATTERY_PCT = 25
CRITICAL_BATTERY_PCT = 15
HIGH_WIND_MPS = 12.0
MIN_GPS_SATS = 6
WEAK_LINK_RSSI = -90

# Frame/telemetry alignment: a frame is matched to the nearest telemetry sample within this window.
ALIGN_TOLERANCE_SECONDS = 5

SEVERITY_ORDER = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def zone_label(zone_id: str | None) -> str:
    if not isinstance(zone_id, str) or not zone_id:   # None / NaN (in transit between zones)
        return "in transit"
    return ZONES.get(zone_id, {}).get("label", zone_id.lower().replace("_", " "))


def zone_center(zone_id: str) -> tuple[float, float]:
    x1, y1, x2, y2 = ZONES[zone_id]["rect"]
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def zone_at(x: float, y: float) -> str | None:
    """Return the most specific zone containing point (x, y). Smaller rectangles win ties."""
    hits = []
    for zid, z in ZONES.items():
        x1, y1, x2, y2 = z["rect"]
        if x1 <= x <= x2 and y1 <= y <= y2:
            hits.append(((x2 - x1) * (y2 - y1), zid))
    return min(hits)[1] if hits else None


def is_night(hour: int) -> bool:
    return hour >= NIGHT_START_HOUR or hour < NIGHT_END_HOUR


def is_business_hours(hour: int) -> bool:
    return BUSINESS_START_HOUR <= hour < BUSINESS_END_HOUR
