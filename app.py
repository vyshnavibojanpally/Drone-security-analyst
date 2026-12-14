"""Drone Security Analyst - dashboard.  Run:  streamlit run app.py"""
from __future__ import annotations

import html
import json
import time
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from drone_agent import config as C
from drone_agent.agent import SecurityAgent
from drone_agent.analyst import Analyst
from drone_agent.rules import RULE_CATALOG
from drone_agent.simulator import build_demo_day

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")

# ------------------------------------------------------------------ palette (dark surface, validated defaults)
KIND_COLORS = {"vehicle": "#338ced", "person": "#e76624", "condition": "#00a888", "animal": "#d28e05"}
SEV = {  # status palette + icon + label: never colour alone
    "CRITICAL": ("#dc3c3d", "⛔"), "HIGH": ("#f18a59", "▲"), "MEDIUM": ("#fbb315", "◆"),
    "LOW": ("#8ab4f8", "●"), "INFO": ("#9c9c9c", "○"),
}
SURFACE, TEXT2 = "#191919", "#9c9c9c"

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .hdr {display:flex; justify-content:space-between; align-items:flex-end; gap:1rem; flex-wrap:wrap;}
  .hdr h1 {margin:0; font-size:1.9rem;}
  .sub {color:#9c9c9c; font-size:0.92rem; margin-top:.2rem;}
  .chip {display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.78rem; margin-left:.35rem;
         border:1px solid #333; background:#1e2125; color:#d6d6d6; white-space:nowrap;}
  .chip.ok {border-color:#0aac23; color:#7ee08d;}
  .chip.off {border-color:#555; color:#bbb;}
  .chip.live {border-color:#dc3c3d; color:#ff8a8a;}
  .summary {border-left:3px solid #338ced; background:#16202c; padding:.8rem 1rem; border-radius:6px; margin:.9rem 0 .4rem;}
  .summary .lbl {font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:#8ab4f8; margin-bottom:.25rem;}
  .summary .txt {font-size:1.02rem; line-height:1.45;}
  .kpi {background:#1b1e22; border:1px solid #2a2e33; border-radius:10px; padding:.7rem .9rem;}
  .kpi .v {font-size:1.6rem; font-weight:650; line-height:1.1;}
  .kpi .l {font-size:.75rem; color:#9c9c9c; text-transform:uppercase; letter-spacing:.06em;}
  .kpi .s {font-size:.78rem; color:#bdbdbd; margin-top:.15rem;}
  .alert {background:#1b1e22; border:1px solid #2a2e33; border-left-width:4px; border-radius:8px;
          padding:.65rem .85rem; margin-bottom:.55rem;}
  .alert .t {font-weight:600; font-size:.97rem;}
  .alert .m {color:#9c9c9c; font-size:.78rem; margin:.1rem 0 .3rem;}
  .alert .r {font-size:.86rem; color:#d6d6d6;}
  .alert .ai {font-size:.85rem; color:#c9dcff; margin-top:.35rem; padding-top:.35rem; border-top:1px dashed #2f3a48;}
  .alert .ctx {font-size:.82rem; color:#bdbdbd; margin-top:.25rem;}
  .sev {display:inline-block; font-size:.7rem; font-weight:700; padding:.08rem .45rem; border-radius:4px;
        margin-right:.4rem; color:#111; vertical-align:middle;}
  .ent {background:#1b1e22; border:1px solid #2a2e33; border-radius:10px; padding:.7rem .85rem; margin-bottom:.6rem; min-height:128px;}
  .ent .t {font-weight:600;}
  .ent .m {color:#9c9c9c; font-size:.78rem;}
  .pill {display:inline-block; font-size:.72rem; padding:.05rem .45rem; border-radius:999px; background:#262a30;
         margin:.15rem .2rem 0 0; color:#d0d0d0;}
  .logrow {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:.83rem; padding:.18rem 0;
           border-bottom:1px solid #22262b;}
  .logrow .tm {color:#8ab4f8; margin-right:.6rem;}
  .dot {display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:.45rem;}
  code.json {font-size:.78rem;}
  .feed {background:#15181c; border:1px solid #2a2e33; border-radius:10px; padding:.7rem .85rem; margin-bottom:.8rem;}
  .feedhdr {font-size:.9rem; margin-bottom:.35rem;}
  .tele {display:flex; flex-wrap:wrap; gap:.35rem .8rem; font-size:.8rem; color:#cfcfcf; margin-bottom:.5rem;}
  .frame {background:#1b1e22; border-radius:8px; padding:.55rem .7rem;}
  .frame .m {color:#8ab4f8; font-size:.7rem; letter-spacing:.06em;}
  .frame .desc {font-size:1rem; line-height:1.4; margin-top:.2rem;}
  .tick {font-size:.8rem; color:#a9a9a9; padding:.1rem 0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
  .tick .tm {color:#6f8fbf; margin-right:.5rem; font-family:ui-monospace,Menlo,monospace;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_resource(show_spinner="Simulating the day and running the agent over every frame…")
def load():
    tel, frames = build_demo_day().run()
    agent = SecurityAgent().run(tel, frames)
    analyst = Analyst(agent)
    summary, s_src = analyst.summary()
    enrich, e_src = analyst.enrich_alerts()
    return {"agent": agent, "analyst": analyst, "telemetry": tel, "frames": frames,
            "summary": summary, "summary_src": s_src, "enrich": enrich, "enrich_src": e_src}


D = load()
agent: SecurityAgent = D["agent"]
analyst: Analyst = D["analyst"]
idx = agent.index
t0 = agent.frames[0].ts.replace(second=0) - timedelta(minutes=1)
t_end = agent.frames[-1].ts.replace(second=0) + timedelta(minutes=1)

# ------------------------------------------------------------------ replay clock (sidebar)
@st.cache_data
def replay_steps(_n_tel: int):
    tel = D["telemetry"]
    missions: dict[str, list] = {}
    for p in tel:
        if p.mission_id:
            missions.setdefault(p.mission_id, [p.ts, p.ts])[1] = p.ts
    spans = sorted(missions.items(), key=lambda kv: kv[1][0])
    out, t = [], t0
    for mid, (ms, me) in spans:
        while t < ms - timedelta(minutes=1):
            out.append(t); t += timedelta(minutes=30)
        t = ms
        while t <= me:
            out.append(t); t += timedelta(seconds=10)
        t = me + timedelta(minutes=1)
    while t < t_end:
        out.append(t); t += timedelta(minutes=30)
    out.append(t_end)
    starts = [ms for _, (ms, _) in spans]
    return out, starts, {mid: (ms, me) for mid, (ms, me) in spans}


steps, mission_starts, mission_spans = replay_steps(len(D["telemetry"]))
labels = [s_.strftime("%H:%M:%S") + (" (+1d)" if s_.date() > t0.date() else "") for s_ in steps]

if "cursor" not in st.session_state:
    st.session_state.cursor = len(steps) - 1
if "playing" not in st.session_state:
    st.session_state.playing = False
SPEEDS = {"1×": 1, "2×": 2, "4×": 4}

with st.sidebar:
    st.markdown("### ⏱ Replay")
    st.caption("Seek and jump here; play/pause from the bar above the map. Steps every 10 s while the drone "
               "flies, 30 min while docked. Processing is causal: you see only what the agent knew at that time.")
    st.session_state.cursor = st.select_slider("Agent clock", options=list(range(len(steps))),
                                               value=st.session_state.cursor, format_func=lambda i: labels[i])
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("⏮", help="Start of day", width="stretch"):
        st.session_state.cursor = 0; st.session_state.playing = False; st.rerun()
    if c2.button("⏸" if st.session_state.playing else "▶", help="Play / pause", width="stretch"):
        st.session_state.playing = not st.session_state.playing
        if st.session_state.cursor >= len(steps) - 1:
            st.session_state.cursor = 0
        st.rerun()
    if c3.button("⏩", help="Jump to next mission", width="stretch"):
        now = steps[st.session_state.cursor]
        nxt = next((m for m in mission_starts if m > now + timedelta(seconds=30)), None)
        if nxt:
            st.session_state.cursor = next(i for i, x in enumerate(steps) if x >= nxt)
        st.rerun()
    if c4.button("⏭", help="Full day", width="stretch"):
        st.session_state.cursor = len(steps) - 1; st.session_state.playing = False; st.rerun()
    st.radio("Speed", list(SPEEDS), index=1, horizontal=True, key="speed")
    st.caption("Jump to a mission:")
    mc = st.columns(3)
    for i, (mid, (ms, _)) in enumerate(mission_spans.items()):
        if mc[i % 3].button(f"{ms:%H:%M}", key=f"jump_{mid}", help=mid, width="stretch"):
            st.session_state.cursor = next(j for j, x in enumerate(steps) if x >= ms)
            st.session_state.playing = True
            st.rerun()
    st.divider()
    st.markdown("### Property")
    st.caption(f"{C.PROPERTY_NAME}\n\nDrone **{C.DRONE_ID}** in dock · zones: {len(C.ZONES)}\n\n"
               f"Registered vehicles: " + ", ".join(f"{r['color']} {r['make']} {r['model']}" for r in C.REGISTERED_VEHICLES))

cursor = steps[st.session_state.cursor]
live = st.session_state.cursor < len(steps) - 1

# ------------------------------------------------------------------ static frames (built once per process)
@st.cache_resource
def tables():
    frames_df = pd.DataFrame([f.to_dict() | {"x": f.telemetry.x if f.telemetry else None,
                                             "y": f.telemetry.y if f.telemetry else None,
                                             "alt": f.telemetry.alt_agl_m if f.telemetry else None}
                              for f in agent.frames])
    frames_df["ts"] = pd.to_datetime(frames_df["ts"])
    det_df = pd.DataFrame([dict(r) for r in idx.db.execute("SELECT * FROM detections")])
    det_df["ts"] = pd.to_datetime(det_df["ts"])
    tel_df = pd.DataFrame([t.to_dict() for t in D["telemetry"]])
    tel_df["ts"] = pd.to_datetime(tel_df["ts"])
    return frames_df, det_df, tel_df, idx.alerts(), idx.logs(), idx.entities()


frames_df, det_df, tel_df, ALL_ALERTS, ALL_LOGS, ALL_ENTITIES = tables()
ENTITY_LABEL = {e["entity_id"]: e["label"] for e in ALL_ENTITIES}


def view(cur: datetime) -> dict:
    """Everything the agent knew at time `cur`."""
    tel_now = tel_df[tel_df.ts <= cur]
    return {
        "cursor": cur,
        "alerts": [a for a in ALL_ALERTS if datetime.fromisoformat(a["ts"]) <= cur],
        "logs": [l for l in ALL_LOGS if datetime.fromisoformat(l["ts"]) <= cur],
        "f": frames_df[frames_df.ts <= cur], "d": det_df[det_df.ts <= cur], "tel": tel_now,
        "last_tel": tel_now.iloc[-1] if len(tel_now) else tel_df.iloc[0],
        "entities": [e for e in ALL_ENTITIES if datetime.fromisoformat(e["first_seen"]) <= cur],
    }


V = view(cursor)
alerts, logs, entities = V["alerts"], V["logs"], V["entities"]


def sev_badge(sev: str) -> str:
    color, icon = SEV[sev]
    return f'<span class="sev" style="background:{color}">{icon} {sev}</span>'


def esc(s) -> str:
    return html.escape(str(s or ""))


# ------------------------------------------------------------------ header
llm_chip = (f'<span class="chip ok">● Gemini connected</span>' if analyst.llm_on else
            '<span class="chip off">○ Gemini offline · rule-based mode</span>')
st.markdown(f"""
<div class="hdr">
  <div><h1>🛰️ Drone Security Analyst</h1>
  <div class="sub">{esc(C.PROPERTY_NAME)} · drone {C.DRONE_ID} · {t0:%a %d %b %Y} 06:00 → {t_end:%a %d %b} {t_end:%H:%M}</div></div>
  <div>{llm_chip}</div>
</div>
<div class="summary"><div class="lbl">AI summary of the day · {esc(D['summary_src'])}</div>
<div class="txt">{esc(D['summary'])}</div></div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ chart builders
def _entity_xy(eid: str, zone: str) -> tuple[float, float]:
    """Stable spot inside the zone for an entity (objects are placed in their zone, not under the drone)."""
    x1, y1, x2, y2 = C.ZONES.get(zone, C.ZONES["DOCK"])["rect"]
    h = sum(ord(c) * (i + 7) for i, c in enumerate(eid))
    fx, fy = 0.25 + (h % 50) / 100, 0.2 + ((h // 50) % 45) / 100
    return x1 + (x2 - x1) * fx, y1 + (y2 - y1) * fy


def property_map(v: dict, height=470):
    cur = v["cursor"]
    lt = v["last_tel"]
    xs = alt.Scale(domain=[-75, 140], nice=False)
    ys = alt.Scale(domain=[-65, 90], nice=False)
    X = lambda f="x": alt.X(f"{f}:Q", scale=xs, axis=None)  # noqa: E731
    Y = lambda f="y": alt.Y(f"{f}:Q", scale=ys, axis=None)  # noqa: E731
    zfill = {"open": "#1f2429", "perimeter": "#262a31", "restricted": "#2b2024"}
    zr = []
    for zid, z in C.ZONES.items():
        x1, y1, x2, y2 = z["rect"]
        kind = "restricted" if z["restricted"] else ("perimeter" if z["perimeter"] else "open")
        zr.append({"zone": z["label"], "x": x1, "x2": x2, "y": y1, "y2": y2, "kind": kind, "fill": zfill[kind],
                   "cx": (x1 + x2) / 2, "cy": y2 - 3})
    zdf = pd.DataFrame(zr)
    zones = alt.Chart(zdf).mark_rect(stroke="#454b53", strokeWidth=1, cornerRadius=3).encode(
        x=X(), x2="x2:Q", y=Y(), y2="y2:Q", fill=alt.Fill("fill:N", scale=None),
        tooltip=[alt.Tooltip("zone:N", title="Zone"), alt.Tooltip("kind:N", title="Type")])
    zlabels = alt.Chart(zdf).mark_text(fontSize=10, color="#7d848c", baseline="top").encode(x=X("cx"), y=Y("cy"), text="zone:N")
    layers = [zones, zlabels]

    air = v["tel"][v["tel"].state != "DOCKED"]
    cur_mission = lt["mission_id"] if lt["state"] != "DOCKED" else None
    old = air[air.mission_id != cur_mission].iloc[::4]
    if len(old):
        layers.append(alt.Chart(old).mark_line(strokeWidth=1, opacity=0.18, color="#9c9c9c").encode(
            x=X(), y=Y(), detail="mission_id:N", order="ts:T"))
    if cur_mission:
        trail = air[air.mission_id == cur_mission]
        layers.append(alt.Chart(trail).mark_line(strokeWidth=2.5, color="#338ced", opacity=0.9).encode(
            x=X(), y=Y(), order="ts:T"))

    # objects: last known zone per entity; recent ones bright + labelled, older ones faded
    d = v["d"].dropna(subset=["entity_id"])
    if len(d):
        last = d.sort_values("ts").groupby("entity_id").tail(1).copy()
        last["px"], last["py"] = zip(*[_entity_xy(e, z) for e, z in zip(last.entity_id, last.zone)])
        last["age_min"] = (cur - last.ts).dt.total_seconds() / 60
        last["recent"] = last.age_min <= 10
        last["name"] = [ENTITY_LABEL.get(e, l) for e, l in zip(last.entity_id, last.label)]
        last["seen"] = last.ts.dt.strftime("%H:%M:%S")
        color = alt.Color("kind:N", scale=alt.Scale(domain=list(KIND_COLORS), range=list(KIND_COLORS.values())),
                          legend=alt.Legend(title=None, orient="bottom", direction="horizontal", labelColor="#cfcfcf"))
        tip = [alt.Tooltip("name:N", title="Object"), alt.Tooltip("entity_id:N", title="Entity"),
               alt.Tooltip("zone:N", title="Zone"), alt.Tooltip("seen:N", title="Last seen")]
        layers.append(alt.Chart(last).mark_circle(stroke="#121416", strokeWidth=2).encode(
            x=X("px"), y=Y("py"), color=color, tooltip=tip,
            size=alt.condition("datum.recent", alt.value(170), alt.value(70)),
            opacity=alt.condition("datum.recent", alt.value(1.0), alt.value(0.35))))
        rec = last[last.recent].copy()
        if len(rec):
            rec["k"] = rec.groupby("zone").cumcount()
            for k, grp in rec.groupby("k"):      # stagger labels of objects sharing a zone
                layers.append(alt.Chart(grp).mark_text(fontSize=11, dy=-14 - 13 * int(k), color="#efefef",
                                                       fontWeight="bold").encode(x=X("px"), y=Y("py"), text="name:N"))
        # alert rings for alerts raised in the last 15 min
        ra = [a for a in v["alerts"] if a["entity_id"] in set(last.entity_id)
              and (cur - datetime.fromisoformat(a["ts"])).total_seconds() <= 900]
        if ra:
            pos = {r.entity_id: (r.px, r.py) for r in last.itertuples()}
            adf = pd.DataFrame([{"px": pos[a["entity_id"]][0], "py": pos[a["entity_id"]][1], "sev": a["severity"],
                                 "title": a["title"]} for a in ra])
            layers.append(alt.Chart(adf).mark_point(size=900, strokeWidth=2.5, filled=False).encode(
                x=X("px"), y=Y("py"), tooltip=alt.Tooltip("title:N", title="Alert"),
                color=alt.Color("sev:N", scale=alt.Scale(domain=list(SEV), range=[c for c, _ in SEV.values()]), legend=None)))

    # the drone: camera footprint + heading-rotated marker
    ddf = pd.DataFrame([{"x": lt["x"], "y": lt["y"],
                         "s": f"{C.DRONE_ID} · {lt['state']} · {lt['alt_agl_m']:.0f} m · {lt['battery_pct']:.0f}%"}])
    if lt["state"] != "DOCKED":
        layers.append(alt.Chart(ddf).mark_circle(size=5200, color="#338ced", opacity=0.13).encode(x=X(), y=Y()))
    layers.append(alt.Chart(ddf).mark_point(shape="triangle-up", size=260, filled=True, color="#ffffff",
                                            stroke="#338ced", strokeWidth=2, angle=float(lt["heading_deg"] or 0)).encode(
        x=X(), y=Y(), tooltip=alt.Tooltip("s:N", title="Drone")))
    return alt.layer(*layers).resolve_scale(color="independent").properties(height=height).configure_view(strokeWidth=0)


def activity_chart(v: dict):
    if v["d"].empty:
        return None
    dom = alt.Scale(domain=[t0.isoformat(), t_end.isoformat()])
    xax = alt.Axis(format="%H:%M", labelColor=TEXT2, grid=False, tickCount=12)
    df = v["d"].copy()
    df["bin"] = df["ts"].dt.floor("30min")
    agg = df.groupby(["bin", "kind"]).size().reset_index(name="detections")
    cur_rule = alt.Chart(pd.DataFrame({"t": [v["cursor"].isoformat()]})).mark_rule(color="#efefef", strokeDash=[3, 3]).encode(
        x=alt.X("t:T", scale=dom))
    bars = alt.Chart(agg).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, stroke=SURFACE, strokeWidth=1).encode(
        x=alt.X("bin:T", title=None, axis=xax, scale=dom),
        y=alt.Y("detections:Q", title="Detections / 30 min", axis=alt.Axis(labelColor=TEXT2, titleColor=TEXT2,
                                                                            gridColor="#2a2e33", tickCount=4)),
        color=alt.Color("kind:N", scale=alt.Scale(domain=list(KIND_COLORS), range=list(KIND_COLORS.values())),
                        legend=alt.Legend(title=None, orient="top", direction="horizontal")),
        order=alt.Order("kind:N"),
        tooltip=[alt.Tooltip("bin:T", title="From", format="%H:%M"), alt.Tooltip("kind:N", title="Kind"),
                 alt.Tooltip("detections:Q", title="Detections")])
    top = (bars + cur_rule).properties(height=160)
    if not v["alerts"]:
        return top.configure_view(strokeWidth=0)
    adf = pd.DataFrame([{"ts": a["ts"], "severity": a["severity"], "title": a["title"]} for a in v["alerts"]])
    adf["ts"] = pd.to_datetime(adf["ts"])
    rug = alt.Chart(adf).mark_point(filled=True, size=110, stroke=SURFACE, strokeWidth=1.5).encode(
        x=alt.X("ts:T", title=None, axis=xax, scale=dom),
        y=alt.Y("severity:N", title=None, sort=list(SEV), axis=alt.Axis(labelColor=TEXT2)),
        color=alt.Color("severity:N", scale=alt.Scale(domain=list(SEV), range=[c for c, _ in SEV.values()]), legend=None),
        shape=alt.Shape("severity:N", scale=alt.Scale(domain=list(SEV), range=["square", "triangle-up", "diamond", "circle", "circle"]),
                        legend=None),
        tooltip=[alt.Tooltip("ts:T", title="Time", format="%H:%M"), alt.Tooltip("severity:N"), alt.Tooltip("title:N", title="Alert")])
    return alt.vconcat(top, (rug + cur_rule).properties(height=110), spacing=6).resolve_scale(color="independent") \
        .configure_view(strokeWidth=0).configure_axis(domainColor="#3a3f45")


def alert_card(a: dict, show_ai=True):
    color, _ = SEV[a["severity"]]
    ai = D["enrich"].get(a["alert_id"]) if show_ai else None
    ai_html = (f'<div class="ai">🧠 <b>AI assessment:</b> {esc(ai.get("assessment"))}<br>'
               f'➜ <b>Recommended:</b> {esc(ai.get("recommendation"))}</div>') if ai else ""
    ctx = f'<div class="ctx">🧩 <b>Context used:</b> {esc(a["context"])}</div>' if a.get("context") else ""
    st.markdown(f"""<div class="alert" style="border-left-color:{color}">
      <div class="t">{sev_badge(a['severity'])}{esc(a['title'])}</div>
      <div class="m">{a['alert_id']} · {a['rule_id']} · {a['category']} · {esc(C.zone_label(a['zone']))}
        {(' · entity ' + a['entity_id']) if a['entity_id'] else ''} · frames {', '.join(map(str, a['frame_ids'])) or '—'}</div>
      <div class="r">✅ <b>Action:</b> {esc(a['recommendation'])}</div>{ctx}{ai_html}</div>""", unsafe_allow_html=True)


def live_feed(v: dict):
    """What the drone sees right now: telemetry readout, current frame, parsed detections, alerts it raised."""
    lt, cur = v["last_tel"], v["cursor"]
    airborne = lt["state"] != "DOCKED"
    state_color = {"DOCKED": "#9c9c9c", "TAKEOFF": "#8ab4f8", "PATROL": "#338ced", "HOVER": "#00a888",
                   "RTH": "#fbb315", "LANDING": "#8ab4f8"}.get(lt["state"], "#9c9c9c")
    head = (f'<div class="feedhdr"><span class="dot" style="background:{state_color}"></span>'
            f'<b>{lt["state"]}</b>{" · " + esc(lt["mission_id"]) if airborne else ""} · {cur:%H:%M:%S}</div>'
            f'<div class="tele">'
            f'<span>📍 {esc(C.zone_label(lt["zone"]))}</span><span>⬆ {lt["alt_agl_m"]:.0f} m</span>'
            f'<span>🔋 {lt["battery_pct"]:.0f}%</span><span>💨 {lt["wind_mps"]:.1f} m/s</span>'
            f'<span>🛰 {lt["gps_sats"]} sats</span><span>📶 {lt["link_rssi"]} dBm</span></div>')
    f = v["f"]
    recent = f[f.ts >= cur - timedelta(seconds=30)] if airborne else f.iloc[0:0]
    if len(recent):
        fr = recent.iloc[-1]
        dets = v["d"][v["d"].frame_id == fr["frame_id"]]
        chips = "".join(
            f'<span class="pill" style="border:1px solid {KIND_COLORS.get(r.kind, "#777")}">'
            f'{esc(ENTITY_LABEL.get(r.entity_id, r.label))} · {esc(r.entity_id)}'
            f'{(" · " + esc(r.actions.replace(",", ", "))) if r.actions else ""}</span>'
            for r in dets.itertuples()) or '<span class="pill">no objects</span>'
        fal = [a for a in v["alerts"] if fr["frame_id"] in a["frame_ids"]]
        al = "".join(f'<div style="margin-top:.35rem">{sev_badge(a["severity"])}{esc(a["title"])}</div>' for a in fal)
        body = (f'<div class="frame"><div class="m">FRAME {fr["frame_id"]} · {fr["ts"]:%H:%M:%S} · '
                f'{esc(C.zone_label(fr["zone"]))} · quality {fr["quality"]:.1f}</div>'
                f'<div class="desc">“{esc(fr["description"])}”</div>'
                f'<div class="m" style="margin-top:.4rem">PARSED → MEMORY</div><div>{chips}</div>{al}</div>')
        ticker = "".join(f'<div class="tick"><span class="tm">{r.ts:%H:%M:%S}</span>{esc(r.description)}</div>'
                         for r in recent.iloc[-6:-1][::-1].itertuples())
        body += f'<div class="m" style="margin-top:.5rem">PREVIOUS FRAMES</div>{ticker}' if ticker else ""
    else:
        nxt = next((m for m in mission_starts if m > cur), None)
        body = (f'<div class="frame"><div class="desc" style="color:#9c9c9c">Drone docked and charging. '
                f'{"Next mission at " + nxt.strftime("%H:%M") + "." if nxt else "No more missions today."} '
                f'Press ⏩ in the sidebar to jump there.</div></div>')
    st.markdown(f'<div class="feed">{head}{body}</div>', unsafe_allow_html=True)


def overview_body():
    """Re-rendered on its own every tick while playing (st.fragment), so playback is smooth."""
    playing = st.session_state.playing
    v = view(steps[st.session_state.cursor])
    al, lt = v["alerts"], v["last_tel"]
    bar = st.columns([1, 1, 1, 6])
    if bar[0].button("⏸ Pause" if playing else "▶ Play", key="fp_play", width="stretch"):
        st.session_state.playing = not playing
        if st.session_state.cursor >= len(steps) - 1:
            st.session_state.cursor = 0
        st.rerun()
    if bar[1].button("⏩ Next mission", key="fp_next", width="stretch"):
        nxt = next((m for m in mission_starts if m > v["cursor"] + timedelta(seconds=30)), None)
        if nxt:
            st.session_state.cursor = next(i for i, x in enumerate(steps) if x >= nxt)
        st.rerun()
    if bar[2].button("⏮ Restart", key="fp_restart", width="stretch"):
        st.session_state.cursor = 0; st.session_state.playing = True; st.rerun()
    state_txt = "PLAYING" if playing else ("PAUSED" if st.session_state.cursor < len(steps) - 1 else "FULL DAY")
    bar[3].markdown(f'<span class="chip live">● {state_txt} · agent clock {v["cursor"]:%H:%M:%S}</span>'
                    f'<span class="chip">step {st.session_state.cursor + 1} / {len(steps)}</span>', unsafe_allow_html=True)
    n_hi = sum(1 for a in al if a["severity"] in ("CRITICAL", "HIGH"))
    kpis = [
        ("Missions flown", v["f"]["mission_id"].nunique(), f"{len(v['tel']):,} telemetry samples"),
        ("Frames indexed", f"{len(v['f']):,}", f"{v['f']['frame_id'].isin(v['d']['frame_id']).sum():,} with objects"),
        ("Detections", f"{len(v['d']):,}", " · ".join(f"{k} {n}" for k, n in v["d"]["kind"].value_counts().items()) or "—"),
        ("Tracked entities", len(v["entities"]), f"{sum(1 for e in v['entities'] if e['kind'] == 'vehicle')} vehicles · "
                                                 f"{sum(1 for e in v['entities'] if e['kind'] == 'person')} people"),
        ("Alerts", len(al), f"{n_hi} high or critical"),
        ("Drone", lt["state"], f"battery {lt['battery_pct']:.0f}% · wind {lt['wind_mps']:.0f} m/s"),
    ]
    for c, (l, val, sub) in zip(st.columns(len(kpis)), kpis):
        c.markdown(f'<div class="kpi"><div class="l">{l}</div><div class="v">{val}</div><div class="s">{esc(sub)}</div></div>',
                   unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("##### Property map")
        st.caption("Blue trail = current mission · ▲ drone (rotates with heading) · shaded circle = camera footprint · "
                   "bright dots = objects seen in the last 10 min · rings = alerts in the last 15 min")
        st.altair_chart(property_map(v), width="stretch")
    with right:
        st.markdown("##### Live feed")
        live_feed(v)
        st.markdown(f"##### Latest alerts ({len(al)})")
        latest = sorted(al, key=lambda a: a["ts"], reverse=True)[:3]
        if not latest:
            st.info("No alerts yet at this point in the day.")
        for a in latest:
            alert_card(a, show_ai=False)
    st.markdown("##### Activity over the day · detections by kind, alerts by severity · dashed line = agent clock")
    ch = activity_chart(v)
    if ch is not None:
        st.altair_chart(ch, width="stretch")
    st.markdown("##### Latest activity")
    for l in [l for l in v["logs"] if l["kind"] != "mission"][-8:][::-1]:
        dot = KIND_COLORS.get(l["kind"], "#dc3c3d" if l["kind"] == "alert" else "#777")
        st.markdown(f'<div class="logrow"><span class="dot" style="background:{dot}"></span>'
                    f'<span class="tm">{l["ts"][11:19]}</span>{esc(l["message"])}</div>', unsafe_allow_html=True)
    # advance the clock for the next tick
    if playing:
        nxt = st.session_state.cursor + SPEEDS[st.session_state.get("speed", "2×")]
        if nxt >= len(steps) - 1:
            st.session_state.cursor = len(steps) - 1
            st.session_state.playing = False
            st.rerun()
        st.session_state.cursor = nxt


# ------------------------------------------------------------------ tabs
tabs = st.tabs(["📍 Overview", "🚨 Alerts", "📜 Activity log", "🗂️ Frame index", "🚗 Entities",
                "📡 Telemetry", "💬 Ask the agent", "⚙️ How it works"])

# ---- Overview (live fragment)
with tabs[0]:
    st.fragment(run_every=0.8 if st.session_state.playing else None)(overview_body)()

# ---- Alerts
with tabs[1]:
    c1, c2, c3 = st.columns([2, 2, 1])
    sev_f = c1.multiselect("Severity", list(SEV), default=["CRITICAL", "HIGH", "MEDIUM", "LOW"])
    cat_f = c2.multiselect("Category", ["security", "safety", "operations"], default=["security", "safety", "operations"])
    srt = c3.radio("Sort", ["Time", "Severity"], horizontal=True)
    shown = [a for a in alerts if a["severity"] in sev_f and a["category"] in cat_f]
    if srt == "Severity":
        shown.sort(key=lambda a: (-C.SEVERITY_ORDER[a["severity"]], a["ts"]))
    st.caption(f"{len(shown)} alert(s). Rules decide **whether** to alert (deterministic, tested); "
               f"Gemini adds the **assessment** using the whole day's context ({D['enrich_src']}).")
    for a in shown:
        alert_card(a)
        with st.expander(f"Evidence for {a['alert_id']}"):
            st.write("**Evidence:** " + " · ".join(a["evidence"]))
            if a["frame_ids"]:
                fr = idx.query_frames(limit=5000)
                fr = [f for f in fr if f["frame_id"] in a["frame_ids"]]
                st.dataframe(pd.DataFrame([{"frame": f["frame_id"], "time": f["ts"][11:19], "zone": f["zone"],
                                            "description": f["description"],
                                            "objects": "; ".join(d["label"] for d in f["detections"])} for f in fr]),
                             hide_index=True, width="stretch")

# ---- Activity log
with tabs[2]:
    c1, c2 = st.columns([3, 2])
    q = c1.text_input("Filter log", placeholder="e.g. F150, garage, hoodie")
    kinds = c2.multiselect("Kinds", ["vehicle", "person", "animal", "condition", "alert", "departed", "mission"],
                           default=["vehicle", "person", "animal", "condition", "alert", "departed", "mission"])
    rows = [l for l in logs if l["kind"] in kinds and (not q or q.lower() in l["message"].lower())]
    st.caption(f"{len(rows)} entries · one line per meaningful change (new entity, new visit, zone change, departure, alert), "
               f"not per frame, so the log stays readable.")
    st.dataframe(pd.DataFrame([{"time": l["ts"][11:19], "kind": l["kind"], "message": l["message"],
                                "zone": C.zone_label(l["zone"]) if l["zone"] else "", "entity": l["entity_id"] or "",
                                "frame": l["frame_id"]} for l in rows]),
                 hide_index=True, width="stretch", height=560,
                 column_config={"message": st.column_config.TextColumn(width="large")})

# ---- Frame index
with tabs[3]:
    st.markdown("Query the frame-by-frame index (SQLite + FTS5) **by object, time, zone or free text**.")
    qc = st.columns(5)
    presets = {"All truck events": ("truck", "", "", ""), "People at night": ("person", "22:00", "05:59", ""),
               "Blue F150": ("blue F150", "", "", ""), "Smoke / fire": ("smoke", "", "", ""),
               "Gate 23:50–00:10": ("", "23:50", "00:10", "")}
    for c, (name, val) in zip(qc, presets.items()):
        if c.button(name, width="stretch"):
            st.session_state.fi_obj, st.session_state.fi_s, st.session_state.fi_e, st.session_state.fi_text = val
    c1, c2, c3, c4, c5 = st.columns([2, 1.4, 1, 1, 2])
    obj = c1.text_input("Object", key="fi_obj", placeholder="truck, person, van, blue F150…")
    zone = c2.selectbox("Zone", ["(any)"] + list(C.ZONES), key="fi_zone")
    s_t = c3.text_input("From (HH:MM)", key="fi_s")
    e_t = c4.text_input("To (HH:MM)", key="fi_e")
    txt = c5.text_input("Free text", key="fi_text", placeholder="hoodie, headlights, ladder…")
    s_dt, e_dt = analyst.to_dt(s_t or None), analyst.to_dt(e_t or None, end=True)
    rows = idx.query_frames(start=s_dt, end=e_dt, obj=obj or None, zone=None if zone == "(any)" else zone,
                            text=txt or None, only_with_detections=bool(obj), limit=2000)
    if obj:
        evs = idx.object_events(obj, s_dt, e_dt)
        st.markdown(f"**{len(evs)} event(s)** for “{esc(obj)}” (contiguous sightings of one entity in one zone)")
        st.dataframe(pd.DataFrame([{"from": e["start"][11:19], "to": e["end"][11:19], "object": e["label"],
                                    "entity": e["entity_id"], "zone": C.zone_label(e["zone"]),
                                    "actions": ", ".join(e["actions"]), "frames": len(e["frames"]),
                                    "first frame": e["frames"][0]} for e in evs]), hide_index=True, width="stretch")
    st.markdown(f"**{len(rows)} frame(s)**")
    st.dataframe(pd.DataFrame([{"frame": r["frame_id"], "time": r["ts"][11:19], "mission": r["mission_id"],
                                "zone": r["zone"], "description": r["description"],
                                "detections": "; ".join(f"{d['label']} [{d['entity_id']}]" for d in r["detections"]),
                                "quality": r["quality"], "alt m": r["alt"], "battery %": r["battery"]} for r in rows]),
                 hide_index=True, width="stretch", height=420,
                 column_config={"description": st.column_config.TextColumn(width="large")})

# ---- Entities
with tabs[4]:
    st.caption("Entity memory links detections across frames and missions: paraphrased descriptions "
               "(“blue Ford F-150”, “blue Ford pickup truck”) resolve to one vehicle; visits are counted from entry "
               "events or after the drone confirms a vehicle has gone.")
    kind_f = st.radio("Show", ["all", "vehicle", "person", "condition", "animal"], horizontal=True)
    ents = [e for e in entities if kind_f == "all" or e["kind"] == kind_f]
    alert_by_entity: dict[str, int] = {}
    for a in alerts:
        if a["entity_id"]:
            alert_by_entity[a["entity_id"]] = alert_by_entity.get(a["entity_id"], 0) + 1
    cols = st.columns(4)
    for i, e in enumerate(ents):
        color = KIND_COLORS.get(e["kind"], "#777")
        visits = "".join(f'<span class="pill">{v["start"][11:16]}–{v["end"][11:16]}</span>' for v in e["visits"])
        badge = '<span class="pill" style="background:#14361b;color:#7ee08d">registered</span>' if e["registered"] else ""
        na = alert_by_entity.get(e["entity_id"], 0)
        al = f'<span class="pill" style="background:#3a1a1a;color:#ff9a9a">{na} alert(s)</span>' if na else ""
        cols[i % 4].markdown(f"""<div class="ent" style="border-top:3px solid {color}">
          <div class="t">{esc(e['label'])}</div>
          <div class="m">{e['entity_id']} · {e['kind']} · {e['sightings']} sightings{(' · ' + esc(e['owner'])) if e['owner'] else ''}</div>
          <div style="margin-top:.3rem">{badge}{al}</div>
          <div class="m" style="margin-top:.35rem">Visits ({len(e['visits'])}):</div><div>{visits}</div>
          <div class="m" style="margin-top:.3rem">Zones: {esc(', '.join(C.zone_label(z) for z in e['zones']))}</div></div>""",
                             unsafe_allow_html=True)

# ---- Telemetry
with tabs[5]:
    st.markdown("Simulated drone telemetry: 1 Hz while airborne, 1/min heartbeat while docked.")
    tsum = analyst.telemetry_summary(None, cursor)["missions"]
    st.dataframe(pd.DataFrame([{"mission": k, "start": v["start"], "end": v["end"],
                                "battery start %": round(v["battery_start"]), "battery end %": round(v["battery_end"]),
                                "max wind m/s": round(v["max_wind"], 1)} for k, v in tsum.items()]),
                 hide_index=True, width="stretch")
    air = V["tel"].copy()

    def tchart(col, title, color, rule=None):
        base = alt.Chart(air).mark_line(strokeWidth=2, color=color, interpolate="step-after").encode(
            x=alt.X("ts:T", title=None, axis=alt.Axis(format="%H:%M", labelColor=TEXT2, grid=False)),
            y=alt.Y(f"{col}:Q", title=title, axis=alt.Axis(labelColor=TEXT2, titleColor=TEXT2, gridColor="#2a2e33",
                                                            tickCount=4)),
            tooltip=[alt.Tooltip("ts:T", format="%H:%M:%S", title="Time"), alt.Tooltip(f"{col}:Q", title=title),
                     alt.Tooltip("state:N"), alt.Tooltip("mission_id:N", title="Mission")])
        layers = base
        if rule is not None:
            layers = base + alt.Chart(pd.DataFrame({"v": [rule]})).mark_rule(strokeDash=[4, 4], color="#dc3c3d").encode(y="v:Q")
        return layers.properties(height=170).configure_view(strokeWidth=0)

    c1, c2 = st.columns(2)
    c1.markdown("**Battery %** · dashed = low-battery threshold")
    c1.altair_chart(tchart("battery_pct", "battery %", "#338ced", C.LOW_BATTERY_PCT), width="stretch")
    c2.markdown("**Wind m/s** · dashed = abort threshold")
    c2.altair_chart(tchart("wind_mps", "wind m/s", "#00a888", C.HIGH_WIND_MPS), width="stretch")
    c1.markdown("**Altitude AGL m**")
    c1.altair_chart(tchart("alt_agl_m", "altitude m", "#e76624"), width="stretch")
    c2.markdown("**Link RSSI dBm**")
    c2.altair_chart(tchart("link_rssi", "rssi dBm", "#9887ef", C.WEAK_LINK_RSSI), width="stretch")
    with st.expander("Raw telemetry around the agent clock"):
        st.dataframe(V["tel"].tail(30), hide_index=True, width="stretch")

# ---- Ask the agent
with tabs[6]:
    mode = "Gemini with tool calling over the index" if analyst.llm_on else "offline intent router (set GEMINI_API_KEY for full chat)"
    st.caption(f"Answers come from the indexed frames, entities and alerts only. Mode: **{mode}**.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    sugg = ["What objects were in the video?", "Show all truck events", "How many times did the blue F150 visit?",
            "What happened at night?", "Is the 02:14 vehicle connected to anything earlier?", "Which alerts need action first?"]
    sc = st.columns(3)
    clicked = None
    for i, s in enumerate(sugg):
        if sc[i % 3].button(s, key=f"sugg{i}", width="stretch"):
            clicked = s
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("trace"):
                with st.expander(f"🔧 {len(m['trace'])} tool call(s) · {m.get('mode', '')}"):
                    for t_ in m["trace"]:
                        st.code(f"{t_['tool']}({json.dumps(t_['args'])})\n→ {t_['result_preview']}", language="text")
    prompt = st.chat_input("Ask about the footage…") or clicked
    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.spinner("Agent is querying the index…"):
            res = analyst.answer(prompt, st.session_state.chat[:-1])
        st.session_state.chat.append({"role": "assistant", "content": res["answer"], "trace": res["trace"], "mode": res["mode"]})
        st.rerun()

# ---- How it works
with tabs[7]:
    st.markdown("##### What it does for a property owner")
    st.markdown("""
A security analyst that never sleeps: it watches every drone flight, **remembers what it has seen across the day**,
and interrupts a person only when something needs action.

| # | Key requirement | How the prototype meets it |
|---|---|---|
| R1 | Real-time security and safety alerts with a recommended action | Every frame is judged on arrival using only earlier data; e.g. loitering flagged at 00:01, 3 min after first sighting |
| R2 | Memory across the whole day | Paraphrases resolve to one vehicle; visits and dwell time are tracked; the 02:14 alert cites the F150's 12:00 and 14:30 visits |
| R3 | Searchable frame index + follow-up questions | Every frame indexed by time, object, zone and text; "show all truck events"; Gemini answers via tools over the index |
""")
    st.markdown("##### Pipeline")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#1f2429", color="#4a5058", fontcolor="#efefef", fontname="Helvetica", fontsize=11];
  edge [color="#7a828c", fontcolor="#9c9c9c", fontname="Helvetica", fontsize=9];
  T [label="telemetry.jsonl\\n1 Hz flight / 1 min dock"]; F [label="frames.jsonl\\ntext description / 5 s"];
  A [label="1 ALIGN\\nnearest telemetry ±5 s\\nzone + image quality"]; P [label="2 PERCEIVE\\ntext → detections\\n(swappable: VLM adapter)"];
  M [label="3 REMEMBER\\nentity memory\\nre-ID · visits · dwell"]; R [label="4 JUDGE\\ndeterministic rules\\ncooldown · supersede"];
  I [label="5 INDEX\\nSQLite + FTS5\\nframes · detections · entities"]; L [label="Gemini\\nassessment · summary", fillcolor="#16202c", color="#338ced"];
  Q [label="6 ASK\\nGemini tool-calling agent\\n(offline router fallback)", fillcolor="#16202c", color="#338ced"];
  D [label="Dashboard\\nreplay · alerts · search · chat"];
  T -> A; F -> A; A -> P -> M -> R; R -> I [label="alerts"]; M -> I; P -> I; T -> R [label="battery/wind/gps"];
  I -> L; I -> Q; L -> D; Q -> D; I -> D;
}""")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Alert rules")
        st.dataframe(pd.DataFrame(RULE_CATALOG, columns=["rule", "severity", "condition"]), hide_index=True, width="stretch")
        st.markdown("##### Design choices")
        st.markdown("""
- **Rules decide, the LLM explains.** Alerts must be reproducible and testable, so the *decision* is deterministic; Gemini adds context-aware assessment and recommendations, and answers questions through tools so it can't invent frames.
- **Telemetry is the source of truth for *where*.** Descriptions often omit location; the aligner maps each frame to the drone's camera footprint.
- **Memory, not frames, is the unit of reasoning.** Re-identification + visit counting is what turns “a blue truck” into “the F150's third visit, now at 02:14 with lights off”.
- **Log changes, index everything.** Every frame is indexed; the log only records meaningful changes.
""")
    with c2:
        st.markdown("##### Raw input sample (simulated)")
        ex_f = next(f for f in agent.frames if "F150" in f.description or "F-150" in f.description)
        ex_t = ex_f.telemetry
        st.markdown("`frames.jsonl`")
        st.code(json.dumps({"frame_id": ex_f.frame_id, "ts": ex_f.ts.isoformat(), "mission_id": ex_f.mission_id,
                            "description": ex_f.description}, indent=1), language="json")
        st.markdown("`telemetry.jsonl` (aligned sample)")
        st.code(json.dumps(ex_t.to_dict(), indent=1), language="json")
        st.markdown("Parsed detections")
        from drone_agent.perception import perceive as _p
        st.code(json.dumps([d.to_dict() for d in _p(ex_f)], indent=1, default=str), language="json")

    st.markdown("##### Scaling to a fleet (proposed, not built)")
    st.markdown("""
The pipeline already processes one event at a time in timestamp order, so scaling changes **where** each stage runs, not **what** it does.

| Concern | Prototype | At fleet scale | Why |
|---|---|---|---|
| Perception | Text parser, in process | Vision model on the dock behind a **keyframe gate** | Most patrol frames are empty scenes; gating cuts model calls and uplink |
| Ingest | Two JSONL files merged by time | Message bus (Kafka/MQTT) partitioned by site ID | Ordered per site, replayable, many producers |
| Memory | Python objects | Per-site state in Redis, snapshotted | Workers restart or move without forgetting visitors |
| Rules | One config file | Per-site settings (hours, zones, registered vehicles) | Owners tune their own site; rules stay auditable |
| Index | One SQLite file | Time-series DB (telemetry) + search index with embeddings (frames) + object storage (media) | A store per query pattern and retention |
| LLM | 2 batched calls/day + Q&A | Only on alerts and questions, cached | Cost grows with incidents, not frames |
| Alerts | Dashboard cards | Push/SMS/guard console with acknowledgement and escalation | A critical alert must reach a person |

**Load estimate:** the scripted day is 624 frames from ~56 min of flight. 1,000 docks on the same schedule ≈ 624k frames/day ≈ 7 frames/s on average:
small for a bus and an index. The cost driver is the vision model, which the keyframe gate controls. The LLM is never on the alert path, so an LLM outage only removes explanations.
""")
