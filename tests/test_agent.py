"""Behavioural tests. Run: .venv/bin/python -m pytest -q"""
from datetime import datetime

import pytest

from drone_agent import config as C
from drone_agent.agent import SecurityAgent
from drone_agent.analyst import Analyst
from drone_agent.models import Frame, TelemetryPoint
from drone_agent.perception import perceive
from drone_agent.simulator import build_demo_day, build_random_day


# ----------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def demo():
    tel, frames = build_demo_day().run()
    agent = SecurityAgent().run(tel, frames)
    return agent, Analyst(agent)


def alerts_by_rule(agent, rule):
    return [a for a in agent.alerts if a.rule_id == rule]


def frame(text, zone="MAIN_GATE", ts=datetime(2026, 12, 13, 12, 0), fid=1):
    f = Frame(frame_id=fid, ts=ts, mission_id="T", description=text)
    f.zone = zone
    return f


def tel(ts, **kw):
    base = dict(ts=ts, drone_id="DR-01", mission_id="M-T", state="PATROL", x=40, y=-50, alt_agl_m=40,
                heading_deg=0, speed_mps=6, gimbal_pitch=-45, battery_pct=80, wind_mps=4, gps_sats=16,
                link_rssi=-60, zone="MAIN_GATE")
    base.update(kw)
    return TelemetryPoint(**base)


# ----------------------------------------------------------------- perception
@pytest.mark.parametrize("text", ["Blue Ford F150 pickup entering through the main gate",
                                  "blue Ford F-150 entering through the main gate",
                                  "Blue F150 pickup truck entering through the main gate"])
def test_truck_parsed_from_paraphrases(text):
    d = perceive(frame(text))
    assert len(d) == 1
    v = d[0]
    assert (v.kind, v.cls, v.color, v.make, v.model) == ("vehicle", "pickup", "blue", "Ford", "F150")
    assert "entering" in v.actions and v.zone == "MAIN_GATE"


def test_empty_scenes_yield_nothing():
    for t in ["Parking lot empty", "No vehicles in the parking area", "Garage doors closed, area clear",
              "Main gate closed, no activity", "En route between zones, nothing of note", "Brief glare on lens, partial view"]:
        assert perceive(frame(t)) == [], t


def test_multi_object_frame():
    d = perceive(frame("White delivery van stopped, driver handing over a parcel"))
    kinds = sorted(x.kind for x in d)
    assert kinds == ["person", "vehicle"]
    person = next(x for x in d if x.kind == "person")
    assert "carrying package" in person.attributes


def test_group_count_and_text_zone_override():
    d = perceive(frame("two individuals with bags walking toward the loading bay", zone="PARKING"))
    assert d[0].count == 2 and d[0].zone == "WAREHOUSE"


def test_telemetry_supplies_zone_when_text_does_not():
    d = perceive(frame("person in dark hoodie standing still", zone="PERIMETER_N"))
    assert d[0].zone == "PERIMETER_N"


# ----------------------------------------------------------------- the brief's examples
def test_truck_logged_correctly(demo):
    agent, _ = demo
    msgs = [l.message for l in agent.logs]
    assert "Blue Ford F150 spotted at main gate, entering, 12:00." in msgs
    assert "Blue Ford F150 spotted at garage, 12:02." in msgs


def test_alert_raised_at_midnight_for_loitering(demo):
    agent, _ = demo
    a = alerts_by_rule(agent, "PERSON_LOITERING")
    assert len(a) == 1
    assert a[0].title == "Person loitering at main gate, 00:01."
    assert a[0].severity == "HIGH"


def test_f150_entered_twice_today(demo):
    agent, _ = demo
    rv = alerts_by_rule(agent, "REPEAT_VISITOR")
    assert rv and rv[0].title == "Blue Ford F150 entered twice today (12:00, 14:30)."
    f150 = [e for e in agent.memory.entities.values() if e.label == "blue Ford F150"]
    assert len(f150) == 1, "all paraphrases must resolve to ONE vehicle entity"
    assert len(f150[0].visits) == 3


def test_night_return_uses_earlier_context(demo):
    agent, _ = demo
    a = alerts_by_rule(agent, "UNKNOWN_VEHICLE_NIGHT")[0]
    assert "headlights off" in a.title
    assert "12:00" in a.context and "14:30" in a.context


def test_registered_vehicles_and_wildlife_never_alert(demo):
    agent, _ = demo
    reg_ids = {e.entity_id for e in agent.memory.entities.values() if e.registered}
    assert len(reg_ids) == 2
    assert not [a for a in agent.alerts if a.entity_id in reg_ids]
    assert not [a for a in agent.alerts if a.entity_id and a.entity_id.startswith("A-")]


def test_parked_all_day_is_one_visit(demo):
    agent, _ = demo
    tesla = next(e for e in agent.memory.entities.values() if "Tesla" in e.label)
    assert len(tesla.visits) == 1


def test_delivery_driver_is_not_loitering(demo):
    agent, _ = demo
    assert all(a.ts.hour in (0, 23) for a in alerts_by_rule(agent, "PERSON_LOITERING"))


# ----------------------------------------------------------------- emergencies
def test_emergency_alerts_present(demo):
    agent, _ = demo
    rules = {a.rule_id for a in agent.alerts}
    for r in ["FIRE_SMOKE", "PERIMETER_BREACH", "RESTRICTED_ZONE", "LOW_BATTERY", "HIGH_WIND", "GATE_OPEN_AFTER_HOURS"]:
        assert r in rules, r
    assert alerts_by_rule(agent, "FIRE_SMOKE")[0].severity == "CRITICAL"


def test_person_down_is_critical_safety():
    ag = SecurityAgent()
    t = datetime(2026, 12, 13, 10, 0)
    ag.on_telemetry(tel(t, zone="WAREHOUSE"))
    _, alerts = ag.on_frame(Frame(1, t, "M-T", "worker collapsed on the floor, not moving"))
    assert alerts and alerts[0].rule_id == "PERSON_DOWN" and alerts[0].category == "safety"


def test_low_battery_alert_once_per_mission():
    ag = SecurityAgent()
    for i in range(30):
        ag.on_telemetry(tel(datetime(2026, 12, 13, 10, 0, i), battery_pct=24 - i * 0.1))
    assert len([a for a in ag.alerts if a.rule_id == "LOW_BATTERY"]) == 1


def test_daytime_person_at_gate_is_not_a_night_alert():
    ag = SecurityAgent()
    t = datetime(2026, 12, 13, 13, 0)
    ag.on_telemetry(tel(t))
    _, alerts = ag.on_frame(Frame(1, t, "M-T", "person walking past the gate"))
    assert alerts == []


def test_cooldown_suppresses_duplicate_alerts():
    ag = SecurityAgent()
    for i in range(60):   # 5 minutes of smoke frames
        t = datetime(2026, 12, 13, 18, 0, 0).replace(minute=i * 5 // 60, second=(i * 5) % 60)
        ag.on_telemetry(tel(t, zone="WAREHOUSE"))
        ag.on_frame(Frame(i + 1, t, "M-T", "smoke rising from the roof"))
    assert len([a for a in ag.alerts if a.rule_id == "FIRE_SMOKE"]) == 1


# ----------------------------------------------------------------- index queries
def test_query_by_object_truck(demo):
    agent, _ = demo
    evs = agent.index.object_events("truck")
    labels = {e["label"] for e in evs}
    assert "blue Ford F150" in labels and "grey Toyota Hilux" in labels
    assert all("Tesla" not in l for l in labels)


def test_query_by_time_window(demo):
    agent, _ = demo
    rows = agent.index.query_frames(start=datetime(2026, 12, 13, 23, 50), end=datetime(2026, 12, 14, 0, 10),
                                    only_with_detections=True)
    assert rows and all(r["zone"] == "MAIN_GATE" for r in rows)
    assert all(d["kind"] == "person" for r in rows for d in r["detections"])


def test_full_text_search(demo):
    agent, _ = demo
    rows = agent.index.query_frames(text="hoodie")
    assert rows and all("hoodie" in r["description"].lower() for r in rows)


# ----------------------------------------------------------------- Q&A (offline router)
def test_followup_what_objects(demo):
    _, an = demo
    ans = an.route("What objects were in the video?")["answer"]
    assert "blue Ford F150" in ans and "fox" in ans


def test_followup_visit_count(demo):
    _, an = demo
    ans = an.route("How many times did the blue F150 visit?")["answer"]
    assert "3 visit(s)" in ans and "12:00" in ans


def test_tool_dispatch_shapes(demo):
    _, an = demo
    assert an.dispatch("list_alerts", {"min_severity": "CRITICAL"})
    hist = an.dispatch("entity_history", {"entity_id": "V-003"})
    assert hist["visit_count"] == 3 and hist["alerts"]
    assert an.to_dt("00:30").day == 14 and an.to_dt("23:30").day == 13


# ----------------------------------------------------------------- dynamic / randomized scenarios
@pytest.mark.parametrize("seed", range(25))
def test_random_scenarios_detect_every_injected_incident(seed):
    sim, truth = build_random_day(seed)
    tel_, frames = sim.run()
    agent = SecurityAgent().run(tel_, frames)
    fired = {(a.rule_id, a.zone) for a in agent.alerts}
    for t in truth:
        assert (t["expected_rule"], t["zone"]) in fired, (seed, t, sorted(fired))
    reg = {e.entity_id for e in agent.memory.entities.values() if e.registered}
    assert not [a for a in agent.alerts if a.entity_id in reg]
