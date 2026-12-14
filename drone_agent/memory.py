"""Entity memory: the agent's context across the whole day.

Links detections in different frames (and different missions) to persistent entities:
  - vehicles are re-identified by attributes (colour + make/model, or colour + class) with
    compatible-match logic, so "blue Ford pickup truck" and "blue F-150" resolve to one vehicle;
  - people are linked by time proximity + zone + clothing compatibility;
  - visits are counted from *entering* events or after the drone has *seen the vehicle gone*
    (absence observations), so a car parked all day is one visit, not one per patrol;
  - dwell time per zone is tracked for loitering.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from . import config as C
from .models import Detection, Entity, Frame

CLASS_COMPAT = {
    "pickup": {"pickup", "truck", "vehicle", "car"},
    "truck": {"pickup", "truck", "vehicle"},
    "sedan": {"sedan", "car", "vehicle"},
    "car": {"sedan", "car", "suv", "vehicle", "pickup"},
    "suv": {"suv", "car", "vehicle"},
    "van": {"van", "vehicle"},
    "vehicle": {"pickup", "truck", "sedan", "car", "suv", "van", "vehicle", "motorcycle"},
    "motorcycle": {"motorcycle", "vehicle"},
    "bicycle": {"bicycle"},
}
CLOTHING = {"dark hoodie": "dark", "dark clothing": "dark", "face covered": "dark", "hi-vis vest": "hivis", "uniform": "uniform"}
STAY_RESET_SECONDS = 120


def _vehicle_signature(d: Detection) -> str:
    return "|".join(str(x or "") for x in (d.color, d.make, d.model, d.cls))


def _registered(d: Detection) -> dict | None:
    for r in C.REGISTERED_VEHICLES:
        if d.make == r["make"] and d.model == r["model"] and (d.color in (None, r["color"])):
            return r
    return None


class EntityMemory:
    def __init__(self):
        self.entities: dict[str, Entity] = {}
        self._counters = {"vehicle": 0, "person": 0, "animal": 0, "condition": 0}
        # per-entity bookkeeping not exposed in the schema
        self._attrs: dict[str, dict] = {}
        self._present: dict[str, bool] = {}       # vehicle believed on site
        self._misses: dict[str, int] = {}         # consecutive frames where its zone was seen without it
        self._last_zone: dict[str, str | None] = {}

    # ---------------------------------------------------------------- helpers
    def _new_id(self, kind: str) -> str:
        self._counters[kind] += 1
        prefix = {"vehicle": "V", "person": "P", "animal": "A", "condition": "C"}[kind]
        return f"{prefix}-{self._counters[kind]:03d}"

    def _vehicle_match(self, d: Detection) -> Entity | None:
        best, best_score = None, 0
        for e in self.entities.values():
            if e.kind != "vehicle":
                continue
            a = self._attrs[e.entity_id]
            if d.color and a["color"] and d.color != a["color"]:
                continue
            if d.make and a["make"] and d.make != a["make"]:
                continue
            if d.model and a["model"] and d.model != a["model"]:
                continue
            if d.cls not in CLASS_COMPAT.get(a["cls"], {a["cls"]}) and a["cls"] not in CLASS_COMPAT.get(d.cls, {d.cls}):
                continue
            score = 1 + (2 if d.model and d.model == a["model"] else 0) + (1 if d.make and d.make == a["make"] else 0) \
                + (1 if d.color and d.color == a["color"] else 0)
            if not d.color and not d.make:
                score -= 1   # a bare "vehicle" should not latch onto a specific car too eagerly
            if score > best_score:
                best, best_score = e, score
        return best if best_score >= 2 else None

    def _person_match(self, d: Detection) -> Entity | None:
        clothes = {CLOTHING[a] for a in d.attributes if a in CLOTHING}
        best = None
        for e in self.entities.values():
            if e.kind != "person":
                continue
            a = self._attrs[e.entity_id]
            if (d.ts - e.last_seen).total_seconds() > C.PERSON_LINK_SECONDS:
                continue
            if a["count"] != d.count and not (a["count"] > 1 and d.count > 1):
                continue
            if clothes and a["clothes"] and not (clothes & a["clothes"]):
                continue
            if best is None or e.last_seen > best.last_seen:
                best = e
        return best

    # ---------------------------------------------------------------- main API
    def observe(self, frame: Frame, dets: list[Detection]) -> list[dict]:
        """Attach entity ids to detections, update memory. Returns memory events:
        {"type": "new_entity"|"new_visit"|"zone_change"|"departed", "entity": Entity, "detection": Detection}
        """
        events: list[dict] = []
        seen_ids: set[str] = set()
        for d in dets:
            if d.kind == "vehicle":
                ev = self._observe_vehicle(d)
            elif d.kind == "person":
                ev = self._observe_person(d)
            else:
                ev = self._observe_other(d)
            seen_ids.add(d.entity_id)
            events.extend(ev)

        # Absence reasoning: if the drone is looking at the zone where a vehicle was parked
        # and the vehicle is not in the frame (twice in a row, decent image quality), it has left.
        if frame.zone and frame.quality >= 0.7:
            for e in self.entities.values():
                if e.kind != "vehicle" or e.entity_id in seen_ids or not self._present.get(e.entity_id):
                    continue
                if self._last_zone.get(e.entity_id) == frame.zone:
                    self._misses[e.entity_id] = self._misses.get(e.entity_id, 0) + 1
                    if self._misses[e.entity_id] >= 2:
                        self._present[e.entity_id] = False
                        if e.visits:
                            e.visits[-1]["left_seen"] = frame.ts
                        events.append({"type": "departed", "entity": e, "detection": None, "ts": frame.ts,
                                       "zone": frame.zone})
        return events

    def _touch(self, e: Entity, d: Detection):
        e.last_seen = d.ts
        e.sightings += 1
        if d.zone and d.zone not in e.zones:
            e.zones.append(d.zone)
        if d.frame_id not in e.frame_ids:
            e.frame_ids.append(d.frame_id)
        d.entity_id = e.entity_id

    def _observe_vehicle(self, d: Detection) -> list[dict]:
        events = []
        e = self._vehicle_match(d)
        if e is None:
            eid = self._new_id("vehicle")
            reg = _registered(d)
            e = Entity(eid, "vehicle", d.label, _vehicle_signature(d), d.ts, d.ts,
                       registered=reg is not None, owner=reg["owner"] if reg else None)
            self.entities[eid] = e
            self._attrs[eid] = {"color": d.color, "make": d.make, "model": d.model, "cls": d.cls}
            e.visits.append({"start": d.ts, "end": d.ts, "zones": [d.zone] if d.zone else []})
            self._present[eid] = True
            self._touch(e, d)
            self._last_zone[eid] = d.zone
            events.append({"type": "new_entity", "entity": e, "detection": d})
            return events

        a = self._attrs[e.entity_id]
        # refine identity when a more specific description arrives
        for k in ("color", "make", "model"):
            if getattr(d, k) and not a[k]:
                a[k] = getattr(d, k)
        if d.model and a["cls"] in ("truck", "vehicle", "car"):
            a["cls"] = d.cls
        if a["make"] and not e.registered:
            reg = _registered(Detection(d.frame_id, d.ts, "vehicle", a["cls"], None, a["color"], a["make"], a["model"]))
            if reg:
                e.registered, e.owner = True, reg["owner"]
        label_parts = [a["color"], a["make"], a["model"]] if a["make"] else [a["color"], a["cls"]]
        e.label = " ".join(p for p in label_parts if p)

        gap = (d.ts - e.last_seen).total_seconds()
        new_visit = (not self._present.get(e.entity_id, True)) or \
                    ("entering" in d.actions and gap > C.VISIT_GAP_SECONDS)
        prev_zone = self._last_zone.get(e.entity_id)
        if new_visit:
            e.visits.append({"start": d.ts, "end": d.ts, "zones": []})
            self._present[e.entity_id] = True
            events.append({"type": "new_visit", "entity": e, "detection": d})
        elif d.zone and d.zone != prev_zone:
            events.append({"type": "zone_change", "entity": e, "detection": d, "from": prev_zone})
        v = e.visits[-1]
        v["end"] = d.ts
        if d.zone and d.zone not in v["zones"]:
            v["zones"].append(d.zone)
        self._misses[e.entity_id] = 0
        self._last_zone[e.entity_id] = d.zone
        self._touch(e, d)
        return events

    def _observe_person(self, d: Detection) -> list[dict]:
        events = []
        e = self._person_match(d)
        clothes = {CLOTHING[a] for a in d.attributes if a in CLOTHING}
        if e is None:
            eid = self._new_id("person")
            e = Entity(eid, "person", d.label, f"person|{d.count}|{','.join(sorted(clothes))}", d.ts, d.ts)
            e.visits.append({"start": d.ts, "end": d.ts, "zones": [d.zone] if d.zone else []})
            self.entities[eid] = e
            self._attrs[eid] = {"count": d.count, "clothes": set(clothes), "attributes": list(d.attributes)}
            e.stay_zone, e.stay_start = d.zone, d.ts
            self._touch(e, d)
            events.append({"type": "new_entity", "entity": e, "detection": d})
            return events
        a = self._attrs[e.entity_id]
        a["clothes"] |= clothes
        for at in d.attributes:
            if at not in a["attributes"]:
                a["attributes"].append(at)
        gap = (d.ts - e.last_seen).total_seconds()
        if d.zone != e.stay_zone or gap > STAY_RESET_SECONDS:
            if d.zone != e.stay_zone:
                events.append({"type": "zone_change", "entity": e, "detection": d, "from": e.stay_zone})
            e.stay_zone, e.stay_start = d.zone, d.ts
        e.visits[-1]["end"] = d.ts
        if d.zone and d.zone not in e.visits[-1]["zones"]:
            e.visits[-1]["zones"].append(d.zone)
        self._touch(e, d)
        return events

    def _observe_other(self, d: Detection) -> list[dict]:
        # conditions / animals: one entity per (class, zone), re-used while it persists
        for e in self.entities.values():
            if e.kind == d.kind and e.signature == f"{d.cls}|{d.zone}" and \
                    (d.ts - e.last_seen) < timedelta(hours=2):
                self._touch(e, d)
                e.visits[-1]["end"] = d.ts
                return []
        eid = self._new_id(d.kind)
        e = Entity(eid, d.kind, d.label, f"{d.cls}|{d.zone}", d.ts, d.ts)
        e.visits.append({"start": d.ts, "end": d.ts, "zones": [d.zone] if d.zone else []})
        self.entities[eid] = e
        self._attrs[eid] = {}
        self._touch(e, d)
        return [{"type": "new_entity", "entity": e, "detection": d}]

    # ---------------------------------------------------------------- queries
    def dwell_seconds(self, e: Entity, now: datetime) -> float:
        if not e.stay_start:
            return 0.0
        return (now - e.stay_start).total_seconds()

    def attributes(self, entity_id: str) -> dict:
        return self._attrs.get(entity_id, {})

    def visit_count(self, entity_id: str) -> int:
        return len(self.entities[entity_id].visits)
