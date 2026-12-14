"""Scenario simulator: produces the two raw input streams the agent consumes.

  telemetry.jsonl  1 Hz while flying, 1/min heartbeat while docked
  frames.jsonl     one text-described frame every FRAME_INTERVAL seconds of flight

The world is modelled as *actors* (vehicles, people, conditions) with presence intervals per zone,
and *missions* (drone flights: a list of zones to visit and how long to hover). A frame's description
is whatever actors are in the zone under the drone at that moment, phrased with a randomly chosen
variant so the perception layer must cope with paraphrase ("F-150", "Ford pickup", "blue truck").

`build_demo_day()` is the scripted day used by the dashboard and the acceptance tests.
`build_random_day(seed)` injects random incidents for dynamic/fuzz testing and returns ground truth.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from . import config as C
from .models import Frame, TelemetryPoint

FRAME_INTERVAL = 5          # seconds between frames while airborne
CRUISE_SPEED = 8.0          # m/s
PATROL_ALT = 40.0
HOVER_ALT = 25.0
DRAIN_PER_MIN = 2.2         # % battery per minute airborne
CHARGE_PER_MIN = 1.5        # % per minute docked
DOCK_XY = C.zone_center("DOCK")


@dataclass
class Presence:
    start: datetime
    end: datetime
    zone: str


@dataclass
class Actor:
    actor_id: str
    phrases: list[str]                     # interchangeable descriptions
    presence: list[Presence] = field(default_factory=list)
    # optional per-zone phrase overrides (e.g. "parked" vs "entering")
    zone_phrases: dict[str, list[str]] = field(default_factory=dict)
    # optional time-windowed phrase overrides: (start, end, phrases)
    timed_phrases: list[tuple[datetime, datetime, list[str]]] = field(default_factory=list)

    def at(self, ts: datetime, zone: str) -> bool:
        return any(p.zone == zone and p.start <= ts <= p.end for p in self.presence)

    def phrase(self, ts: datetime, zone: str, rng: random.Random) -> str:
        for s, e, ph in self.timed_phrases:
            if s <= ts <= e:
                return rng.choice(ph)
        if zone in self.zone_phrases:
            return rng.choice(self.zone_phrases[zone])
        return rng.choice(self.phrases)


@dataclass
class Mission:
    mission_id: str
    start: datetime
    plan: list[tuple[str, int]]            # (zone, hover_seconds)
    trigger: str = "scheduled patrol"
    start_battery: float | None = None     # override (e.g. dock charging fault)
    wind_gust: tuple[datetime, datetime, float] | None = None
    rth_on_low_battery: bool = True


EMPTY_SCENES = {
    "MAIN_GATE": ["Main gate closed, no activity", "Gate area clear, road outside empty", "Closed gate, nobody around"],
    "DRIVEWAY": ["Empty driveway", "Driveway clear", "No movement on the driveway"],
    "GARAGE": ["Garage doors closed, area clear", "Nothing near the garage", "Garage forecourt empty"],
    "PARKING": ["Parking lot empty", "No vehicles in the parking area", "Empty parking bays"],
    "WAREHOUSE": ["Warehouse doors shut, no activity", "Warehouse loading bay quiet", "Nothing moving at the warehouse"],
    "BACKYARD": ["Backyard quiet", "Lawn and backyard clear", "No activity in the backyard"],
    "PERIMETER_N": ["North fence intact, no activity", "Fence line clear on the north side"],
    "PERIMETER_E": ["East fence intact, nothing nearby", "Fence line clear on the east side"],
    "DOCK": ["Dock pad clear"],
}

NOISE_PHRASES = ["Camera adjusting exposure, scene unclear", "Brief glare on lens, partial view"]


class Simulator:
    def __init__(self, day: datetime, actors: list[Actor], missions: list[Mission], seed: int = 7):
        self.day = day
        self.actors = actors
        self.missions = sorted(missions, key=lambda m: m.start)
        self.rng = random.Random(seed)

    # ---------------- flight path ----------------
    def _flight_segments(self, m: Mission):
        """Yield (t_offset_s, x, y, alt, state, heading, speed) at 1 Hz for the whole mission."""
        pts = []
        x, y = DOCK_XY
        t = 0
        for _ in range(10):                                   # takeoff
            pts.append((t, x, y, PATROL_ALT * (_ + 1) / 10, "TAKEOFF", 0.0, 0.0)); t += 1
        alt = PATROL_ALT
        for zone, hover in m.plan:
            tx, ty = C.zone_center(zone)
            dist = math.hypot(tx - x, ty - y)
            steps = max(1, int(dist / CRUISE_SPEED))
            heading = (math.degrees(math.atan2(tx - x, ty - y)) + 360) % 360
            for i in range(1, steps + 1):
                px, py = x + (tx - x) * i / steps, y + (ty - y) * i / steps
                pts.append((t, px, py, PATROL_ALT, "PATROL", heading, CRUISE_SPEED)); t += 1
            x, y = tx, ty
            for i in range(hover):
                # slow orbit-ish jitter so positions are not perfectly static
                jx = x + 2.0 * math.sin(i / 15)
                jy = y + 2.0 * math.cos(i / 15)
                pts.append((t, jx, jy, HOVER_ALT, "HOVER", heading, 0.4)); t += 1
        # return to dock
        dist = math.hypot(DOCK_XY[0] - x, DOCK_XY[1] - y)
        steps = max(1, int(dist / CRUISE_SPEED))
        heading = (math.degrees(math.atan2(DOCK_XY[0] - x, DOCK_XY[1] - y)) + 360) % 360
        for i in range(1, steps + 1):
            px, py = x + (DOCK_XY[0] - x) * i / steps, y + (DOCK_XY[1] - y) * i / steps
            pts.append((t, px, py, PATROL_ALT, "RTH", heading, CRUISE_SPEED)); t += 1
        for i in range(10):
            pts.append((t, DOCK_XY[0], DOCK_XY[1], PATROL_ALT * (9 - i) / 10, "LANDING", 0.0, 0.0)); t += 1
        return pts

    def _rth_path(self, t0: int, x: float, y: float):
        pts = []
        t = t0
        dist = math.hypot(DOCK_XY[0] - x, DOCK_XY[1] - y)
        steps = max(1, int(dist / CRUISE_SPEED))
        heading = (math.degrees(math.atan2(DOCK_XY[0] - x, DOCK_XY[1] - y)) + 360) % 360
        for i in range(1, steps + 1):
            px, py = x + (DOCK_XY[0] - x) * i / steps, y + (DOCK_XY[1] - y) * i / steps
            pts.append((t, px, py, PATROL_ALT, "RTH", heading, CRUISE_SPEED)); t += 1
        for i in range(10):
            pts.append((t, DOCK_XY[0], DOCK_XY[1], PATROL_ALT * (9 - i) / 10, "LANDING", 0.0, 0.0)); t += 1
        return pts

    # ---------------- scene description ----------------
    def describe(self, ts: datetime, zone: str | None) -> str:
        if zone is None:
            return "En route between zones, nothing of note"
        if self.rng.random() < 0.03:
            return self.rng.choice(NOISE_PHRASES)
        present = [a for a in self.actors if a.at(ts, zone)]
        if not present:
            return self.rng.choice(EMPTY_SCENES.get(zone, ["Area clear"]))
        clauses = [a.phrase(ts, zone, self.rng) for a in present]
        where = C.zone_label(zone)
        text = "; ".join(clauses)
        # Sometimes the describer omits the location (telemetry must supply it), sometimes includes it.
        if self.rng.random() < 0.5 and where not in text.lower():
            text = f"{text} at the {where}"
        return text[0].upper() + text[1:]

    # ---------------- run ----------------
    def run(self) -> tuple[list[TelemetryPoint], list[Frame]]:
        telemetry: list[TelemetryPoint] = []
        frames: list[Frame] = []
        battery = 100.0
        cursor = self.day.replace(hour=5, minute=50, second=0)
        end_of_sim = self.day + timedelta(days=1, hours=6)
        frame_id = 0

        def heartbeat(ts: datetime, batt: float):
            telemetry.append(TelemetryPoint(
                ts=ts, drone_id=C.DRONE_ID, mission_id=None, state="DOCKED", x=DOCK_XY[0], y=DOCK_XY[1],
                alt_agl_m=0.0, heading_deg=0.0, speed_mps=0.0, gimbal_pitch=0.0, battery_pct=round(batt, 1),
                wind_mps=round(3.5 + self.rng.uniform(-1, 1.5), 1), gps_sats=self.rng.randint(14, 18),
                link_rssi=self.rng.randint(-55, -45), zone="DOCK"))

        for m in self.missions + [None]:
            next_start = m.start if m else end_of_sim
            # docked: heartbeat each minute, charging
            while cursor < next_start:
                heartbeat(cursor, battery)
                battery = min(100.0, battery + CHARGE_PER_MIN)
                cursor += timedelta(minutes=1)
            if m is None:
                break
            if m.start_battery is not None:
                battery = m.start_battery
            path = self._flight_segments(m)
            aborted = False
            i = 0
            while i < len(path):
                t_off, x, y, alt, state, heading, speed = path[i]
                ts = m.start + timedelta(seconds=t_off)
                wind = 4.0 + 1.2 * math.sin(t_off / 40) + self.rng.uniform(-0.6, 0.6)
                if m.wind_gust and m.wind_gust[0] <= ts <= m.wind_gust[1]:
                    wind = m.wind_gust[2] + self.rng.uniform(-0.8, 0.8)
                dist = math.hypot(x, y)
                rssi = int(-50 - dist * 0.18 + self.rng.uniform(-3, 3))
                zone = C.zone_at(x, y) if state in ("PATROL", "HOVER") else ("DOCK" if state in ("TAKEOFF", "LANDING") else C.zone_at(x, y))
                tp = TelemetryPoint(
                    ts=ts, drone_id=C.DRONE_ID, mission_id=m.mission_id, state=state, x=round(x, 1), y=round(y, 1),
                    alt_agl_m=round(alt, 1), heading_deg=round(heading), speed_mps=round(speed, 1),
                    gimbal_pitch=-45.0 if state == "PATROL" else (-70.0 if state == "HOVER" else 0.0),
                    battery_pct=round(battery, 1), wind_mps=round(wind, 1), gps_sats=self.rng.randint(13, 18),
                    link_rssi=rssi, zone=zone)
                telemetry.append(tp)
                if state in ("PATROL", "HOVER") and t_off % FRAME_INTERVAL == 0:
                    frame_id += 1
                    desc = self.describe(ts, zone)
                    if wind > C.HIGH_WIND_MPS:
                        desc = f"{desc}; image shaky from strong wind"
                    frames.append(Frame(frame_id=frame_id, ts=ts, mission_id=m.mission_id, description=desc))
                battery -= DRAIN_PER_MIN / 60 * (1.4 if wind > C.HIGH_WIND_MPS else 1.0)
                # Drone-side failsafe: return home early on high wind or low battery.
                if not aborted and state in ("PATROL", "HOVER") and (
                        (m.rth_on_low_battery and battery < C.LOW_BATTERY_PCT - 3) or wind > C.HIGH_WIND_MPS + 1.5):
                    aborted = True
                    path = path[:i + 1] + self._rth_path(t_off + 1, x, y)
                i += 1
            cursor = m.start + timedelta(seconds=path[-1][0] + 1)
            cursor = cursor.replace(second=0) + timedelta(minutes=1)
        return telemetry, frames


# ======================================================================
#  Scripted demo day
# ======================================================================
def _t(day: datetime, hhmm: str, plus_days: int = 0) -> datetime:
    h, m = hhmm.split(":")[:2]
    s = int(hhmm.split(":")[2]) if hhmm.count(":") == 2 else 0
    return day.replace(hour=int(h), minute=int(m), second=s) + timedelta(days=plus_days)


def build_demo_day(day: datetime | None = None, seed: int = 7) -> Simulator:
    day = (day or datetime(2026, 12, 13)).replace(hour=0, minute=0, second=0, microsecond=0)
    T = lambda s, d=0: _t(day, s, d)  # noqa: E731

    f150_variants = ["blue Ford F150 pickup", "blue Ford F-150", "blue F150 pickup truck", "blue Ford pickup truck"]
    actors = [
        # Registered vehicles (should never alert)
        Actor("tesla", ["white Tesla Model 3 parked", "white Tesla Model 3 parked in a bay"],
              [Presence(T("07:45"), T("18:30"), "PARKING")]),
        Actor("hilux", ["grey Toyota Hilux parked by the garage", "grey Toyota Hilux pickup parked"],
              [Presence(T("06:30"), T("17:00"), "GARAGE")]),
        Actor("worker", ["worker in hi-vis vest moving pallets", "staff member in hi-vis vest at the loading bay"],
              [Presence(T("08:00"), T("17:30"), "WAREHOUSE")]),

        # Blue F150, visit 1 (12:00): enters gate -> driveway -> parks at garage, driver delivers a package
        Actor("f150", [v for v in f150_variants],
              [Presence(T("12:00:00"), T("12:01:30"), "MAIN_GATE"), Presence(T("12:01:30"), T("12:02:30"), "DRIVEWAY"),
               Presence(T("12:02:30"), T("12:25"), "GARAGE"),
               # visit 2 (14:30) -> parks in parking lot
               Presence(T("14:30:00"), T("14:31:30"), "MAIN_GATE"), Presence(T("14:31:30"), T("14:32:30"), "DRIVEWAY"),
               Presence(T("14:32:30"), T("14:50"), "PARKING"),
               # visit 3 (02:14 next day) -> lights off in parking lot
               Presence(T("02:14:00", 1), T("02:15:00", 1), "MAIN_GATE"),
               Presence(T("02:15:00", 1), T("02:45", 1), "PARKING")],
              zone_phrases={"MAIN_GATE": [f"{v} entering through the main gate" for v in f150_variants],
                            "DRIVEWAY": [f"{v} driving up the driveway" for v in f150_variants],
                            "GARAGE": [f"{v} parked" for v in f150_variants],
                            "PARKING": [f"{v} parked" for v in f150_variants]},
              timed_phrases=[(T("02:14", 1), T("02:15", 1), [f"{v} entering with headlights off" for v in f150_variants]),
                             (T("02:15", 1), T("02:45", 1), [f"{v} parked with headlights off" for v in f150_variants])]),
        Actor("f150_driver", ["man carrying a package to the garage door", "person carrying a parcel toward the garage"],
              [Presence(T("12:03"), T("12:08"), "GARAGE")]),

        # Smoke at dumpster beside warehouse during the evening patrol (safety)
        Actor("smoke", ["thin smoke rising from the dumpster beside the building", "smoke coming from a dumpster"],
              [Presence(T("18:02"), T("18:40"), "WAREHOUSE")]),
        Actor("van", ["white delivery van stopped, driver handing over a parcel", "white van waiting outside"],
              [Presence(T("18:00"), T("18:08"), "MAIN_GATE")]),

        # Midnight loiterer at main gate: arrives 23:58, still there 00:01+ (PDF example alert)
        Actor("loiterer", ["person in dark hoodie standing near the gate", "individual in a dark hoodie lingering by the gate",
                           "person in dark clothing standing still beside the gate post"],
              [Presence(T("23:58"), T("00:06", 1), "MAIN_GATE")],
              timed_phrases=[(T("00:04", 1), T("00:06", 1), ["person in dark hoodie peering through the gate, using a phone light",
                                                             "person in a dark hoodie looking through the gate bars"])]),

        # 02:17 two people with tools at the warehouse (restricted, after hours) + one at east fence
        Actor("intruders", ["two people carrying tools near the warehouse door", "two individuals with bags walking toward the loading bay"],
              [Presence(T("02:17", 1), T("02:40", 1), "WAREHOUSE")]),
        Actor("climber", ["person climbing over the fence", "figure climbing the fence carrying a bag"],
              [Presence(T("02:16", 1), T("02:19", 1), "PERIMETER_E")]),

        # Dawn: gate left open; a fox (animal - must not alert)
        Actor("gate_open", ["main gate left open", "gate standing open"],
              [Presence(T("02:14", 1), T("06:00", 1), "MAIN_GATE")]),
        Actor("fox", ["a fox crossing the lawn", "small animal, looks like a fox, running across the grass"],
              [Presence(T("05:30", 1), T("05:40", 1), "BACKYARD")]),
    ]

    full = [(z, 20) for z in C.PATROL_ROUTE]
    missions = [
        Mission("M-0601", T("06:00"), full, "scheduled dawn patrol"),
        Mission("M-0900", T("09:00"), full, "scheduled patrol"),
        Mission("M-1200", T("11:59:30"), [("MAIN_GATE", 80), ("DRIVEWAY", 40), ("GARAGE", 360)], "gate sensor: vehicle at gate"),
        Mission("M-1430", T("14:29:30"), [("MAIN_GATE", 80), ("DRIVEWAY", 40), ("PARKING", 240)], "gate sensor: vehicle at gate"),
        Mission("M-1500", T("15:05"), full, "scheduled patrol",
                wind_gust=(T("15:07:30"), T("15:10"), 14.0)),
        Mission("M-1800", T("18:00"), full[:4] + [("WAREHOUSE", 120)], "scheduled patrol"),
        Mission("M-2355", T("23:55"), [("MAIN_GATE", 600), ("DRIVEWAY", 20), ("GARAGE", 20)], "scheduled night patrol"),
        Mission("M-0213", T("02:13", 1), [("MAIN_GATE", 60), ("PERIMETER_E", 120), ("WAREHOUSE", 300), ("PARKING", 600)],
                "gate sensor: gate opened", start_battery=44.0),
        Mission("M-0530", T("05:30", 1), full, "scheduled dawn patrol"),
    ]
    return Simulator(day, actors, missions, seed=seed)


# ======================================================================
#  Random scenarios for dynamic testing
# ======================================================================
RANDOM_INCIDENTS = {
    "night_loiter": ("PERSON_LOITERING", ["person in dark hoodie standing by the {z}", "individual lingering near the {z}"]),
    "unknown_vehicle_night": ("UNKNOWN_VEHICLE_NIGHT", ["red Honda Civic parked with lights off", "black sedan parked, engine running"]),
    "smoke": ("FIRE_SMOKE", ["smoke rising from the roof", "flames and smoke near the bins"]),
    "fence_climb": ("PERIMETER_BREACH", ["person climbing the fence", "someone scaling the fence with a ladder"]),
    "person_down": ("PERSON_DOWN", ["person lying motionless on the ground", "worker collapsed on the floor, not moving"]),
}


def build_random_day(seed: int) -> tuple[Simulator, list[dict]]:
    """Random scenario: 3 incidents of random type/zone/time, each with a mission that observes it.

    Returns the simulator and ground truth [{"incident", "expected_rule", "zone", "start"}].
    """
    rng = random.Random(seed)
    day = datetime(2026, 12, 13)
    actors, missions, truth = [], [], []
    used_hours: set[int] = set()
    for k in range(3):
        incident = rng.choice(list(RANDOM_INCIDENTS))
        rule, phrases = RANDOM_INCIDENTS[incident]
        if incident in ("night_loiter", "unknown_vehicle_night"):
            hour = rng.choice([h for h in (22, 23, 0, 1, 2, 3) if h not in used_hours])
        else:
            hour = rng.choice([h for h in range(6, 22) if h not in used_hours])
        used_hours.add(hour)
        plus = 1 if hour < 6 else 0
        start = day.replace(hour=hour, minute=rng.randint(5, 40)) + timedelta(days=plus)
        if incident == "night_loiter":
            zone = rng.choice(["MAIN_GATE", "PERIMETER_N", "PERIMETER_E"])
        elif incident == "unknown_vehicle_night":
            zone = rng.choice(["PARKING", "DRIVEWAY"])
        elif incident == "fence_climb":
            zone = rng.choice(["PERIMETER_N", "PERIMETER_E"])
        else:
            zone = rng.choice(["WAREHOUSE", "GARAGE", "BACKYARD", "PARKING"])
        label = C.zone_label(zone)
        actors.append(Actor(f"inc{k}", [p.format(z=label) for p in phrases], [Presence(start, start + timedelta(minutes=12), zone)]))
        missions.append(Mission(f"M-R{k}", start - timedelta(seconds=30), [(zone, 420)], f"random incident {incident}"))
        truth.append({"incident": incident, "expected_rule": rule, "zone": zone, "start": start})
    # a registered vehicle present all day, observed by a daytime patrol: must never alert
    actors.append(Actor("tesla", ["white Tesla Model 3 parked"], [Presence(day.replace(hour=6), day.replace(hour=21), "PARKING")]))
    free = [h for h in range(7, 20) if h not in used_hours]
    missions.append(Mission("M-RP", day.replace(hour=rng.choice(free), minute=50), [(z, 15) for z in C.PATROL_ROUTE]))
    return Simulator(day, actors, missions, seed=seed), truth


def write_jsonl(telemetry: list[TelemetryPoint], frames: list[Frame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "telemetry.jsonl", "w") as f:
        for t in telemetry:
            f.write(json.dumps(t.to_dict()) + "\n")
    with open(out_dir / "frames.jsonl", "w") as f:
        for fr in frames:
            f.write(json.dumps({"frame_id": fr.frame_id, "ts": fr.ts.isoformat(), "mission_id": fr.mission_id,
                                "description": fr.description}) + "\n")


def read_jsonl(in_dir: Path) -> tuple[list[TelemetryPoint], list[Frame]]:
    telemetry, frames = [], []
    with open(in_dir / "telemetry.jsonl") as f:
        for line in f:
            d = json.loads(line)
            d["ts"] = datetime.fromisoformat(d["ts"])
            telemetry.append(TelemetryPoint(**d))
    with open(in_dir / "frames.jsonl") as f:
        for line in f:
            d = json.loads(line)
            frames.append(Frame(frame_id=d["frame_id"], ts=datetime.fromisoformat(d["ts"]),
                                mission_id=d["mission_id"], description=d["description"]))
    return telemetry, frames
