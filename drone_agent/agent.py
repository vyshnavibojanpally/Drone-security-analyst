"""The streaming agent loop: ALIGN -> PERCEIVE -> REMEMBER -> JUDGE -> INDEX.

Processing is causal: each frame is handled using only telemetry and memory up to its timestamp,
exactly as it would be on a live feed. The dashboard's replay mode just reveals results up to a time cursor.
"""
from __future__ import annotations

import bisect
from datetime import datetime
from pathlib import Path

from . import config as C
from .index import FrameIndex
from .memory import EntityMemory
from .models import Alert, Frame, LogEntry, TelemetryPoint
from .perception import perceive
from .rules import FRAME_RULES, TELEMETRY_RULES, RuleContext, RuleEngine, hhmm


def _cap(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


ACTION_PHRASES = {"entering": "entering", "exiting": "leaving", "parked": "parked", "driving": "driving",
                  "walking": "walking", "running": "running", "standing": "standing", "lingering": "lingering",
                  "inspecting": "inspecting the gate", "climbing": "climbing", "down": "lying on the ground",
                  "working": "working", "crouching": "crouching"}


def describe_action(d) -> str:
    """'carrying' + attribute 'carrying package' -> 'carrying a package'."""
    for a in d.actions:
        if a == "carrying":
            item = next((x.split(" ", 1)[1] for x in d.attributes if x.startswith("carrying ")), None)
            if item:
                return f"carrying {'a ' if not item.endswith('s') else ''}{item}"
            continue
        if a in ACTION_PHRASES:
            return ACTION_PHRASES[a]
    return ""


class SecurityAgent:
    def __init__(self, db_path: str | Path = ":memory:"):
        self.memory = EntityMemory()
        self.rules = RuleEngine()
        self.index = FrameIndex(db_path)
        self.logs: list[LogEntry] = []
        self._tel: list[TelemetryPoint] = []
        self._tel_ts: list[datetime] = []
        self._last_state: str | None = None
        self._logged_in_mission: set[tuple[str, str]] = set()
        self._mission_stats: dict[str, dict] = {}
        self.frames: list[Frame] = []

    # ------------------------------------------------------------ helpers
    def _log(self, ts, kind, msg, zone=None, frame_id=None, entity_id=None):
        entry = LogEntry(ts=ts, frame_id=frame_id, kind=kind, message=msg, zone=zone, entity_id=entity_id)
        self.logs.append(entry)
        self.index.add_log(entry)

    def align(self, frame: Frame) -> Frame:
        """Attach the nearest telemetry sample (within tolerance); derive zone and image quality from it."""
        i = bisect.bisect_left(self._tel_ts, frame.ts)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(self._tel):
                dt = abs((self._tel[j].ts - frame.ts).total_seconds())
                if dt <= C.ALIGN_TOLERANCE_SECONDS and (best is None or dt < best[0]):
                    best = (dt, self._tel[j])
        if best:
            t = best[1]
            frame.telemetry = t
            frame.zone = t.zone
            q = 1.0
            if t.wind_mps > C.HIGH_WIND_MPS:
                q *= 0.6
            if t.alt_agl_m > 60:
                q *= 0.8
            if t.link_rssi < C.WEAK_LINK_RSSI:
                q *= 0.7
            frame.quality = q
        return frame

    # ------------------------------------------------------------ stream handlers
    def on_telemetry(self, t: TelemetryPoint) -> list[Alert]:
        self._tel.append(t)
        self._tel_ts.append(t.ts)
        if t.state != self._last_state:
            if t.state == "TAKEOFF":
                self._log(t.ts, "mission", f"Drone {t.drone_id} launched mission {t.mission_id}, {hhmm(t.ts)}.", "DOCK")
            elif t.state == "RTH":
                self._log(t.ts, "mission", f"Mission {t.mission_id} returning to dock (battery {t.battery_pct:.0f}%), "
                                           f"{hhmm(t.ts)}.", t.zone)
            elif t.state == "DOCKED" and self._last_state == "LANDING":
                self._log(t.ts, "mission", self._mission_summary(), "DOCK")
            self._last_state = t.state
        if t.state == "DOCKED":
            return []
        alerts = self.rules.evaluate(RuleContext(t.ts, None, [], self.memory, t), TELEMETRY_RULES)
        if alerts and t.mission_id:
            st = self._mission_stats.setdefault(t.mission_id, {"frames": 0, "zones": set(), "objects": set(), "alerts": 0})
            st["alerts"] += len(alerts)
        for a in alerts:
            self.index.add_alert(a)
        return alerts

    def _mission_summary(self) -> str:
        mid = self._tel[-2].mission_id if len(self._tel) > 1 else None
        st = self._mission_stats.get(mid, {"frames": 0, "zones": set(), "objects": set(), "alerts": 0})
        objs = ", ".join(sorted(st["objects"])) or "no activity"
        return (f"Mission {mid} complete: {st['frames']} frames over {len(st['zones'])} zones; "
                f"seen: {objs}; {st['alerts']} alert(s). Docked, {hhmm(self._tel[-1].ts)}.")

    def on_frame(self, frame: Frame) -> tuple[list, list[Alert]]:
        self.align(frame)
        dets = perceive(frame)
        st = self._mission_stats.setdefault(frame.mission_id, {"frames": 0, "zones": set(), "objects": set(), "alerts": 0})
        st["frames"] += 1
        if frame.zone:
            st["zones"].add(frame.zone)
        events = self.memory.observe(frame, dets)
        self.frames.append(frame)
        self.index.add_frame(frame)
        for d in dets:
            self.index.add_detection(d)
        self._log_events(frame, events, dets)
        ctx = RuleContext(frame.ts, frame, dets, self.memory, frame.telemetry, events)
        alerts = self.rules.evaluate(ctx, FRAME_RULES)
        st["alerts"] += len(alerts)
        for d in dets:
            if d.entity_id:
                st["objects"].add(self.memory.entities[d.entity_id].label)
        for a in alerts:
            self.index.add_alert(a)
            self._log(a.ts, "alert", f"ALERT [{a.severity}] {a.title}", a.zone, frame.frame_id, a.entity_id)
        return dets, alerts

    def _log_events(self, frame: Frame, events: list[dict], dets):
        mission = frame.mission_id or ""
        handled = set()
        for ev in events:
            e, d = ev["entity"], ev["detection"]
            where = C.zone_label(d.zone if d else ev.get("zone"))
            t = hhmm(frame.ts)
            handled.add(e.entity_id)
            self._logged_in_mission.add((mission, e.entity_id))
            if ev["type"] == "new_entity":
                if e.kind == "vehicle" and e.registered:
                    msg = f"Registered {e.label} ({e.owner}) seen at {where}, {t}."
                elif e.kind == "animal":
                    msg = f"{_cap(e.label)} seen at {where}, {t} (wildlife, no action)."
                elif e.kind == "condition":
                    msg = f"{_cap(e.label)} observed at {where}, {t}."
                else:
                    act = describe_action(d)
                    action = f", {act}" if act else ""
                    msg = f"{_cap(d.label)} spotted at {where}{action}, {t}."
            elif ev["type"] == "new_visit":
                msg = f"{_cap(e.label)} entered again at {where}, {t} (visit {len(e.visits)} today)."
            elif ev["type"] == "zone_change":
                msg = f"{_cap(e.label)} spotted at {where}, {t}."
            elif ev["type"] == "departed":
                msg = f"{_cap(e.label)} no longer at {where} (absence confirmed), {t}."
            else:
                continue
            self._log(frame.ts, e.kind if ev["type"] != "departed" else "departed", msg,
                      d.zone if d else ev.get("zone"), frame.frame_id, e.entity_id)
        # first sighting of an already-known entity in this mission ("still parked")
        for d in dets:
            if d.entity_id and d.entity_id not in handled and (mission, d.entity_id) not in self._logged_in_mission:
                e = self.memory.entities[d.entity_id]
                self._logged_in_mission.add((mission, d.entity_id))
                if e.kind in ("vehicle", "condition"):
                    reg = "Registered " if e.registered else ""
                    self._log(frame.ts, e.kind, f"{reg}{e.label} still at {C.zone_label(d.zone)} "
                                                f"(first seen {hhmm(e.first_seen)}), {hhmm(frame.ts)}.",
                              d.zone, frame.frame_id, e.entity_id)

    # ------------------------------------------------------------ batch run
    def run(self, telemetry: list[TelemetryPoint], frames: list[Frame]) -> "SecurityAgent":
        stream = [(t.ts, 0, t) for t in telemetry] + [(f.ts, 1, f) for f in frames]
        stream.sort(key=lambda x: (x[0], x[1]))
        for _, kind, item in stream:
            if kind == 0:
                self.on_telemetry(item)
            else:
                self.on_frame(item)
        self.index.add_telemetry_batch(telemetry)
        self.index.upsert_entities(list(self.memory.entities.values()))
        self.index.commit()
        return self

    @property
    def alerts(self) -> list[Alert]:
        return self.rules.alerts
