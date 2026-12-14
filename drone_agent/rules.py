"""Alert rules. Deterministic by design: they decide *whether* to alert, so every alert is
reproducible and unit-testable. The LLM layer only adds assessment and advice on top.

Each rule receives a RuleContext and returns zero or more Alert drafts. The engine then applies
per-(rule, subject) cooldowns and suppresses generic alerts when a more specific one fired for the
same entity in the same frame (e.g. "person in restricted zone" supersedes "person at night").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from . import config as C
from .memory import EntityMemory
from .models import Alert, Detection, Entity, Frame, TelemetryPoint


@dataclass
class RuleContext:
    ts: datetime
    frame: Frame | None
    detections: list[Detection]
    memory: EntityMemory
    telemetry: TelemetryPoint | None
    memory_events: list[dict] = field(default_factory=list)


def hhmm(ts: datetime) -> str:
    return ts.strftime("%H:%M")


def _cap(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


def _visit_times(e: Entity) -> str:
    return ", ".join(hhmm(v["start"]) for v in e.visits)


def _draft(rule_id, severity, category, title, ctx: RuleContext, recommendation, zone=None, entity=None,
           evidence=None, context="", priority=10) -> dict:
    return {"rule_id": rule_id, "severity": severity, "category": category, "title": title, "zone": zone,
            "entity_id": entity.entity_id if entity else None, "frame_ids": [ctx.frame.frame_id] if ctx.frame else [],
            "evidence": evidence or [], "recommendation": recommendation, "context": context, "priority": priority}


# ------------------------------------------------------------------ person rules
def rule_perimeter_breach(ctx: RuleContext):
    for d in ctx.detections:
        if d.kind == "person" and ("climbing" in d.actions or "carrying ladder" in d.attributes) \
                and (C.ZONES.get(d.zone, {}).get("perimeter") or "fence" in d.text):
            e = ctx.memory.entities[d.entity_id]
            yield _draft("PERIMETER_BREACH", "CRITICAL", "security",
                         f"Perimeter breach: {d.label} climbing at {C.zone_label(d.zone)}, {hhmm(ctx.ts)}.", ctx,
                         "Treat as active intrusion: notify on-call security and police, keep the drone tracking the "
                         "person, and switch on perimeter floodlights.",
                         zone=d.zone, entity=e, evidence=[d.text], priority=1)


def rule_person_down(ctx: RuleContext):
    for d in ctx.detections:
        if d.kind == "person" and "down" in d.actions:
            e = ctx.memory.entities[d.entity_id]
            yield _draft("PERSON_DOWN", "CRITICAL", "safety",
                         f"Possible medical emergency: person down at {C.zone_label(d.zone)}, {hhmm(ctx.ts)}.", ctx,
                         "Call emergency services and the site first-aider now; hold the drone overhead to guide responders.",
                         zone=d.zone, entity=e, evidence=[d.text], priority=1)


def rule_loitering(ctx: RuleContext):
    for d in ctx.detections:
        if d.kind != "person":
            continue
        # purposeful activity (deliveries, staff at work) is not loitering; restricted zones have their own rule
        if "working" in d.actions or "carrying package" in d.attributes or "hi-vis vest" in d.attributes \
                or C.ZONES.get(d.zone, {}).get("restricted") and not C.ZONES[d.zone].get("perimeter"):
            continue
        e = ctx.memory.entities[d.entity_id]
        dwell = ctx.memory.dwell_seconds(e, ctx.ts)
        if dwell >= C.LOITER_SECONDS and e.stay_zone == d.zone:
            night = C.is_night(ctx.ts.hour)
            sensitive = C.ZONES.get(d.zone, {}).get("perimeter") or C.ZONES.get(d.zone, {}).get("restricted")
            sev = "HIGH" if (night or sensitive and not C.is_business_hours(ctx.ts.hour)) else "MEDIUM"
            mins = int(dwell // 60)
            yield _draft("PERSON_LOITERING", sev, "security",
                         f"Person loitering at {C.zone_label(d.zone)}, {hhmm(ctx.ts)}.", ctx,
                         ("Dispatch a guard to the gate and issue a talk-down warning over the drone speaker; "
                          "keep recording and keep the drone on station until the person leaves.") if night else
                         "Ask reception to check whether a visitor is expected; send a guard if not.",
                         zone=d.zone, entity=e,
                         evidence=[d.text, f"stationary in {C.zone_label(d.zone)} for {mins} min "
                                           f"(since {hhmm(e.stay_start)})"],
                         context=f"{e.entity_id} first seen {hhmm(e.first_seen)}; dwell {mins} min.", priority=2)


def rule_restricted_after_hours(ctx: RuleContext):
    if C.is_business_hours(ctx.ts.hour):
        return
    for d in ctx.detections:
        if d.kind == "person" and C.ZONES.get(d.zone, {}).get("restricted") and not C.ZONES[d.zone].get("perimeter"):
            e = ctx.memory.entities[d.entity_id]
            tools = [a for a in d.attributes if a.startswith("carrying")]
            yield _draft("RESTRICTED_ZONE", "HIGH", "security",
                         f"{_cap(d.label)} in restricted {C.zone_label(d.zone)} after hours, {hhmm(ctx.ts)}.", ctx,
                         "Likely unauthorised entry: notify security, check the warehouse door/alarm status, and "
                         "keep the drone on the group.",
                         zone=d.zone, entity=e, evidence=[d.text] + tools, priority=3)


def rule_night_person(ctx: RuleContext):
    if not C.is_night(ctx.ts.hour):
        return
    for ev in ctx.memory_events:
        if ev["type"] == "new_entity" and ev["entity"].kind == "person":
            d = ev["detection"]
            sev = "HIGH" if C.ZONES.get(d.zone, {}).get("perimeter") or C.ZONES.get(d.zone, {}).get("restricted") else "MEDIUM"
            yield _draft("NIGHT_PERSON", sev, "security",
                         f"{_cap(d.label)} detected at {C.zone_label(d.zone)} at night, {hhmm(ctx.ts)}.", ctx,
                         "Keep the drone observing; if the person stays or approaches the fence/gate, escalate to a guard.",
                         zone=d.zone, entity=ev["entity"], evidence=[d.text], priority=5)


# ------------------------------------------------------------------ vehicle rules
def rule_unknown_vehicle_night(ctx: RuleContext):
    if not C.is_night(ctx.ts.hour):
        return
    for ev in ctx.memory_events:
        e = ev["entity"]
        if e.kind != "vehicle" or e.registered or ev["type"] not in ("new_entity", "new_visit"):
            continue
        d = ev["detection"]
        prior = e.visits[:-1]
        context = (f"Seen {len(prior)} time(s) earlier: " + ", ".join(
            f"{hhmm(v['start'])} ({'/'.join(C.zone_label(z) for z in v['zones'])})" for v in prior)) if prior else \
            "Not seen before today."
        extra = " with headlights off" if "headlights off" in d.attributes else ""
        yield _draft("UNKNOWN_VEHICLE_NIGHT", "HIGH", "security",
                     f"Unregistered {e.label} on site at night{extra}, {C.zone_label(d.zone)}, {hhmm(ctx.ts)}.", ctx,
                     ("This vehicle visited earlier today; the night return suggests reconnaissance. Send a guard, "
                      "capture the number plate with a low pass, and check what was delivered/taken earlier.")
                     if prior else "Send a guard to identify the vehicle and capture the number plate.",
                     zone=d.zone, entity=e, evidence=[d.text] + d.attributes, context=context, priority=2)


def rule_repeat_visitor(ctx: RuleContext):
    for ev in ctx.memory_events:
        e = ev["entity"]
        if ev["type"] != "new_visit" or e.kind != "vehicle" or e.registered:
            continue
        n = len(e.visits)
        if n >= C.REPEAT_VISIT_COUNT:
            times = {2: "twice", 3: "three times"}.get(n, f"{n} times")
            yield _draft("REPEAT_VISITOR", "LOW" if n == 2 else "MEDIUM", "security",
                         f"{_cap(e.label)} entered {times} today ({_visit_times(e)}).", ctx,
                         "Unregistered repeat visitor: confirm with the site manager whether it is expected; register it "
                         "if legitimate so future visits are not flagged.",
                         zone=ev["detection"].zone, entity=e, evidence=[ev["detection"].text],
                         context=f"Visits: {_visit_times(e)}", priority=6)


# ------------------------------------------------------------------ scene conditions
def rule_fire_smoke(ctx: RuleContext):
    for d in ctx.detections:
        if d.kind == "condition" and d.cls in ("smoke", "fire"):
            yield _draft("FIRE_SMOKE", "CRITICAL", "safety",
                         f"{'Fire' if d.cls == 'fire' else 'Smoke'} detected at {C.zone_label(d.zone)}, {hhmm(ctx.ts)}.", ctx,
                         "Alert the fire service and on-site staff, evacuate the warehouse area, and keep the drone "
                         "upwind at a safe distance to monitor spread.",
                         zone=d.zone, entity=ctx.memory.entities.get(d.entity_id), evidence=[d.text], priority=1)


def rule_gate_open(ctx: RuleContext):
    if C.is_business_hours(ctx.ts.hour):
        return
    for d in ctx.detections:
        if d.kind == "condition" and d.cls == "gate_open":
            yield _draft("GATE_OPEN_AFTER_HOURS", "MEDIUM", "security",
                         f"Main gate open after hours, {hhmm(ctx.ts)}.", ctx,
                         "Close and lock the gate remotely if possible; review who opened it.",
                         zone="MAIN_GATE", entity=ctx.memory.entities.get(d.entity_id), evidence=[d.text], priority=7)


# ------------------------------------------------------------------ telemetry / flight safety
def rule_battery(ctx: RuleContext):
    t = ctx.telemetry
    if not t or t.state in ("DOCKED", "LANDING", "TAKEOFF"):
        return
    if t.battery_pct < C.CRITICAL_BATTERY_PCT:
        yield _draft("CRITICAL_BATTERY", "CRITICAL", "operations",
                     f"Drone battery critical ({int(t.battery_pct)}%) during {t.mission_id}, {hhmm(ctx.ts)}.", ctx,
                     "Force landing at nearest safe point; incident coverage lost until a backup drone launches.",
                     zone=t.zone, evidence=[f"battery {t.battery_pct}%"], priority=1)
    elif t.battery_pct < C.LOW_BATTERY_PCT:
        yield _draft("LOW_BATTERY", "HIGH", "operations",
                     f"Drone battery low ({int(t.battery_pct)}%) during {t.mission_id}, returning to dock, {hhmm(ctx.ts)}.", ctx,
                     "Return to dock and hot-swap/charge; if an incident is in progress, dispatch a guard to keep eyes on it.",
                     zone=t.zone, evidence=[f"battery {t.battery_pct}%", f"state {t.state}"], priority=2)


def rule_wind(ctx: RuleContext):
    t = ctx.telemetry
    if t and t.state not in ("DOCKED",) and t.wind_mps > C.HIGH_WIND_MPS:
        yield _draft("HIGH_WIND", "MEDIUM", "operations",
                     f"High wind {t.wind_mps:.0f} m/s during {t.mission_id}, {hhmm(ctx.ts)}.", ctx,
                     "Abort patrol and return to dock; frames captured now are low quality, so re-fly the "
                     "uninspected zones when wind drops.",
                     zone=t.zone, evidence=[f"wind {t.wind_mps} m/s (limit {C.HIGH_WIND_MPS})"], priority=4)


def rule_gps_link(ctx: RuleContext):
    t = ctx.telemetry
    if not t or t.state == "DOCKED":
        return
    if t.gps_sats < C.MIN_GPS_SATS:
        yield _draft("GPS_DEGRADED", "HIGH", "operations", f"GPS degraded ({t.gps_sats} satellites), {hhmm(ctx.ts)}.", ctx,
                     "Switch to hover/vision positioning and return to dock.", zone=t.zone,
                     evidence=[f"gps_sats {t.gps_sats}"], priority=3)
    if t.link_rssi < C.WEAK_LINK_RSSI:
        yield _draft("LINK_WEAK", "MEDIUM", "operations", f"Weak control link ({t.link_rssi} dBm), {hhmm(ctx.ts)}.", ctx,
                     "Reduce range or altitude; prepare for automatic return-to-home.", zone=t.zone,
                     evidence=[f"rssi {t.link_rssi} dBm"], priority=4)


FRAME_RULES = [rule_perimeter_breach, rule_person_down, rule_fire_smoke, rule_loitering, rule_restricted_after_hours,
               rule_unknown_vehicle_night, rule_night_person, rule_repeat_visitor, rule_gate_open]
TELEMETRY_RULES = [rule_battery, rule_wind, rule_gps_link]

RULE_CATALOG = [
    ("PERIMETER_BREACH", "CRITICAL", "Person climbing or carrying a ladder at a perimeter fence"),
    ("PERSON_DOWN", "CRITICAL", "Person lying / collapsed / motionless (medical)"),
    ("FIRE_SMOKE", "CRITICAL", "Smoke or fire anywhere on the property"),
    ("PERSON_LOITERING", "HIGH/MEDIUM", f"Person stationary in one zone >= {C.LOITER_SECONDS // 60} min (HIGH at night)"),
    ("RESTRICTED_ZONE", "HIGH", "Person in warehouse/backyard outside business hours"),
    ("UNKNOWN_VEHICLE_NIGHT", "HIGH", "Unregistered vehicle arrives/seen at night; cites earlier visits"),
    ("NIGHT_PERSON", "MEDIUM/HIGH", "Any new person at night (superseded by more specific rules)"),
    ("REPEAT_VISITOR", "LOW/MEDIUM", f"Unregistered vehicle with >= {C.REPEAT_VISIT_COUNT} entries today"),
    ("GATE_OPEN_AFTER_HOURS", "MEDIUM", "Main gate open outside business hours"),
    ("LOW_BATTERY / CRITICAL_BATTERY", "HIGH/CRITICAL", f"Airborne battery < {C.LOW_BATTERY_PCT}% / < {C.CRITICAL_BATTERY_PCT}%"),
    ("HIGH_WIND", "MEDIUM", f"Wind > {C.HIGH_WIND_MPS:.0f} m/s while flying"),
    ("GPS_DEGRADED / LINK_WEAK", "HIGH/MEDIUM", f"< {C.MIN_GPS_SATS} satellites / RSSI < {C.WEAK_LINK_RSSI} dBm"),
]


class RuleEngine:
    def __init__(self):
        self._last_fired: dict[tuple, datetime] = {}
        self._seq = 0
        self.alerts: list[Alert] = []

    def _subject(self, draft: dict, ctx: RuleContext) -> tuple:
        subj = draft["entity_id"] or draft["zone"] or (ctx.telemetry.mission_id if ctx.telemetry else None)
        if draft["category"] == "operations" and ctx.telemetry:
            subj = ctx.telemetry.mission_id   # one battery/wind alert per mission
        return (draft["rule_id"], subj)

    def evaluate(self, ctx: RuleContext, rules) -> list[Alert]:
        drafts = [d for r in rules for d in r(ctx)]
        # supersede: keep only the most specific (lowest priority number) person alert per entity per frame
        by_entity: dict[str, int] = {}
        for d in drafts:
            if d["entity_id"]:
                by_entity[d["entity_id"]] = min(by_entity.get(d["entity_id"], 99), d["priority"])
        out = []
        for d in sorted(drafts, key=lambda x: x["priority"]):
            # generic rules give way to a more specific alert on the same entity in the same frame
            if d["rule_id"] in ("NIGHT_PERSON", "REPEAT_VISITOR") and by_entity.get(d["entity_id"], 99) < d["priority"]:
                continue
            key = self._subject(d, ctx)
            last = self._last_fired.get(key)
            cooldown = 6 * 3600 if d["category"] == "operations" or d["rule_id"] == "REPEAT_VISITOR" else C.ALERT_COOLDOWN_SECONDS
            if d["rule_id"] == "REPEAT_VISITOR":
                key = (key[0], key[1], len(ctx.memory.entities[d["entity_id"]].visits))
                last = self._last_fired.get(key)
            if last and (ctx.ts - last).total_seconds() < cooldown:
                continue
            self._last_fired[key] = ctx.ts
            self._seq += 1
            a = Alert(alert_id=f"AL-{self._seq:03d}", ts=ctx.ts, rule_id=d["rule_id"], severity=d["severity"],
                      category=d["category"], title=d["title"], zone=d["zone"], entity_id=d["entity_id"],
                      frame_ids=d["frame_ids"], evidence=d["evidence"], recommendation=d["recommendation"],
                      context=d["context"])
            self.alerts.append(a)
            out.append(a)
        return out
