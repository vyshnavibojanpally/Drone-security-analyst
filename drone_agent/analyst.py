"""The reasoning layer on top of the pipeline:

  * day summary      - one sentence for the whole "video" (the day's footage)
  * alert enrichment - an assessment + recommendation per alert that uses the full day's context
  * Q&A agent        - Gemini function calling over the frame index (tools below); a deterministic
                       router answers when no LLM is available, so the dashboard always works.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta

from . import config as C
from .agent import SecurityAgent
from .llm import Gemini, LLMError, available

SYSTEM_QA = f"""You are the security analyst agent for {C.PROPERTY_NAME}, watching it through docked drone {C.DRONE_ID}.
You answer questions about one monitored day (06:00 to 06:00 next morning) using ONLY the tools provided, which
query an index of every drone frame, detection, tracked entity, alert and telemetry sample.
Rules:
- Always call tools before answering factual questions; never invent frames, times or objects.
- Times are 24h local "HH:MM"; times between 00:00 and 05:59 belong to the night at the end of the monitored day.
- Cite evidence compactly: times, zone names, entity ids (e.g. V-003) and frame ids (e.g. frame 412).
- Be concise: a direct answer first, then up to 5 short bullet points. When relevant, end with a recommendation.
Zones: {", ".join(f"{k} ({v['label']})" for k, v in C.ZONES.items())}.
Registered vehicles: {", ".join(f"{r['color']} {r['make']} {r['model']}" for r in C.REGISTERED_VEHICLES)}."""

TOOLS = [
    {"name": "search_frames",
     "description": "Search indexed frames. Combine any filters. Returns frames with their detections.",
     "parameters": {"type": "OBJECT", "properties": {
         "object": {"type": "STRING", "description": "object words, e.g. 'truck', 'blue F150', 'person', 'smoke', 'van'"},
         "zone": {"type": "STRING", "description": "zone id, e.g. MAIN_GATE"},
         "start_time": {"type": "STRING", "description": "HH:MM"}, "end_time": {"type": "STRING", "description": "HH:MM"},
         "text": {"type": "STRING", "description": "free-text search over frame descriptions"},
         "limit": {"type": "INTEGER"}}}},
    {"name": "object_events",
     "description": "Group detections of an object type into events (one per entity per contiguous sighting). "
                    "Best for 'show all truck events' or 'when did people appear'.",
     "parameters": {"type": "OBJECT", "properties": {
         "object": {"type": "STRING"}, "start_time": {"type": "STRING"}, "end_time": {"type": "STRING"}},
         "required": ["object"]}},
    {"name": "list_alerts", "description": "Alerts raised, optionally filtered by minimum severity and time.",
     "parameters": {"type": "OBJECT", "properties": {
         "min_severity": {"type": "STRING", "description": "INFO|LOW|MEDIUM|HIGH|CRITICAL"},
         "start_time": {"type": "STRING"}, "end_time": {"type": "STRING"}}}},
    {"name": "list_entities", "description": "Tracked entities (vehicles, people, animals, conditions) with visit history.",
     "parameters": {"type": "OBJECT", "properties": {"kind": {"type": "STRING", "description": "vehicle|person|animal|condition"}}}},
    {"name": "entity_history", "description": "Full history for one entity id: visits, zones, related alerts, sample frames.",
     "parameters": {"type": "OBJECT", "properties": {"entity_id": {"type": "STRING"}}, "required": ["entity_id"]}},
    {"name": "activity_log", "description": "Chronological activity log lines, optionally within a time window.",
     "parameters": {"type": "OBJECT", "properties": {"start_time": {"type": "STRING"}, "end_time": {"type": "STRING"}}}},
    {"name": "telemetry_summary", "description": "Drone flight summary (missions, battery, wind, altitude) for a time window.",
     "parameters": {"type": "OBJECT", "properties": {"start_time": {"type": "STRING"}, "end_time": {"type": "STRING"}}}},
    {"name": "day_overview", "description": "Counts of frames, detections, entities, alerts; missions flown.",
     "parameters": {"type": "OBJECT", "properties": {}}},
]


class Analyst:
    def __init__(self, agent: SecurityAgent):
        self.agent = agent
        self.idx = agent.index
        first = agent.frames[0].ts if agent.frames else datetime(2026, 12, 13, 6)
        self.day = first.replace(hour=0, minute=0, second=0, microsecond=0)
        self.llm = Gemini()

    @property
    def llm_on(self) -> bool:
        return available()

    # ------------------------------------------------------------ time helpers
    def to_dt(self, hhmm: str | None, end: bool = False) -> datetime | None:
        if not hhmm:
            return None
        m = re.match(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*$", str(hhmm).lower())
        if not m:
            try:
                return datetime.fromisoformat(hhmm)
            except ValueError:
                return None
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if m.group(3) == "pm" and h < 12:
            h += 12
        if m.group(3) == "am" and h == 12:
            h = 0
        dt = self.day.replace(hour=h % 24, minute=mi)
        if h < 6:
            dt += timedelta(days=1)
        if end:
            dt += timedelta(seconds=59)
        return dt

    # ------------------------------------------------------------ tools
    def dispatch(self, name: str, args: dict):
        a = args or {}
        s, e = self.to_dt(a.get("start_time")), self.to_dt(a.get("end_time"), end=True)
        if name == "search_frames":
            rows = self.idx.query_frames(start=s, end=e, obj=a.get("object"), zone=a.get("zone"), text=a.get("text"),
                                         only_with_detections=bool(a.get("object")), limit=int(a.get("limit") or 25))
            return {"count": len(rows), "frames": [
                {"frame_id": r["frame_id"], "time": r["ts"][11:19], "zone": r["zone"], "description": r["description"],
                 "objects": [f"{d['label']} [{d['entity_id']}] {d['actions']}" for d in r["detections"]]} for r in rows]}
        if name == "object_events":
            evs = self.idx.object_events(a.get("object", ""), s, e)
            return {"count": len(evs), "events": [
                {"entity": ev["entity_id"], "label": ev["label"], "zone": ev["zone"], "from": ev["start"][11:16],
                 "to": ev["end"][11:16], "frames": len(ev["frames"]), "first_frame": ev["frames"][0],
                 "actions": ev["actions"]} for ev in evs[:40]]}
        if name == "list_alerts":
            al = self.idx.alerts(a.get("min_severity"), s, e)
            return [{"id": x["alert_id"], "time": x["ts"][11:16], "severity": x["severity"], "title": x["title"],
                     "entity": x["entity_id"], "context": x["context"], "recommendation": x["recommendation"],
                     "frames": x["frame_ids"]} for x in al]
        if name == "list_entities":
            return [{"id": x["entity_id"], "kind": x["kind"], "label": x["label"], "registered": x["registered"],
                     "visits": [v["start"][11:16] for v in x["visits"]], "zones": x["zones"], "sightings": x["sightings"]}
                    for x in self.idx.entities(a.get("kind"))]
        if name == "entity_history":
            eid = a.get("entity_id", "").upper()
            ent = next((x for x in self.idx.entities() if x["entity_id"] == eid), None)
            if not ent:
                return {"error": f"no entity {eid}"}
            ent = dict(ent)
            fids = ent.pop("frame_ids")
            ent["frame_count"] = len(fids)
            ent["sample_frames"] = [{"frame_id": r["frame_id"], "time": r["ts"][11:19], "description": r["description"]}
                                    for r in self.idx.query_frames(entity_id=eid, limit=400)[::max(1, len(fids) // 6)][:6]]
            ent["alerts"] = [x["title"] for x in self.idx.alerts() if x["entity_id"] == eid]
            return ent
        if name == "activity_log":
            return [f"{l['ts'][11:16]} {l['message']}" for l in self.idx.logs(s, e) if l["kind"] != "mission"][:80]
        if name == "telemetry_summary":
            return self.telemetry_summary(s, e)
        if name == "day_overview":
            st = self.idx.stats()
            st["window"] = f"{self.agent.frames[0].ts:%H:%M} to {self.agent.frames[-1].ts:%H:%M}" if self.agent.frames else ""
            return st
        return {"error": f"unknown tool {name}"}

    def telemetry_summary(self, s=None, e=None) -> dict:
        rows = [r for r in self.idx.telemetry(s, e) if r["state"] != "DOCKED"]
        missions: dict[str, dict] = {}
        for r in rows:
            m = missions.setdefault(r["mission_id"], {"start": r["ts"][11:16], "end": r["ts"][11:16],
                                                      "battery_start": r["battery"], "battery_end": r["battery"],
                                                      "max_wind": 0.0, "early_rth": False})
            m["end"] = r["ts"][11:16]; m["battery_end"] = r["battery"]
            m["max_wind"] = max(m["max_wind"], r["wind"])
        return {"missions": missions, "airborne_samples": len(rows)}

    # ------------------------------------------------------------ summary
    def _digest(self) -> str:
        st = self.idx.stats()
        ents = self.idx.entities()
        lines = [f"Window: {self.agent.frames[0].ts:%H:%M} on {self.day:%d %b} to {self.agent.frames[-1].ts:%H:%M} next morning; "
                 f"{st['missions']} missions, {st['frames']} frames, {st['detections']} detections."]
        lines.append("Entities: " + "; ".join(
            f"{x['entity_id']} {x['label']}{' (registered)' if x['registered'] else ''} visits {','.join(v['start'][11:16] for v in x['visits'])}"
            for x in ents))
        lines.append("Alerts: " + "; ".join(f"{a['alert_id']} {a['severity']} {a['title']} [{a['context']}]"
                                            for a in self.idx.alerts()))
        return "\n".join(lines)

    def fallback_summary(self) -> str:
        al = self.idx.alerts()
        st = self.idx.stats()
        crit = [a for a in al if a["severity"] == "CRITICAL"]
        rep = [e for e in self.idx.entities("vehicle") if not e["registered"] and e["visit_count"] >= 2]
        s = (f"Across {st['missions']} drone missions the agent indexed {st['frames']} frames and raised {len(al)} alerts")
        if crit:
            c = crit[-1]
            s += (f", the most serious being a {c['rule_id'].replace('_', ' ').lower()} at the "
                  f"{C.zone_label(c['zone'])} at {c['ts'][11:16]}")
        if rep:
            s += f", with an unregistered {rep[0]['label']} visiting {rep[0]['visit_count']} times including after midnight"
        return s + "."

    def summary(self) -> tuple[str, str]:
        """(sentence, source) where source is 'gemini' | 'cache' | 'template'."""
        key = Gemini.cache_key("summary-v1", self._digest())
        hit = self.llm.cached(key)
        if hit:
            return hit.strip(), "gemini (cached)"
        if self.llm_on:
            try:
                text = self.llm.generate(
                    "Write ONE sentence (max 45 words) summarising this day of drone security footage for the property "
                    "owner. Mention the most important incident and the link between related events.\n\n" + self._digest(),
                    system="You are a concise security analyst.", cache_key=key)
                return text.strip(), "gemini"
            except LLMError:
                pass
        return self.fallback_summary(), "template"

    # ------------------------------------------------------------ alert enrichment
    def enrich_alerts(self) -> tuple[dict, str]:
        """{alert_id: {"assessment", "recommendation", "priority"}} from one batched LLM call."""
        key = Gemini.cache_key("enrich-v1", self._digest())
        hit = self.llm.cached(key)
        source = "gemini (cached)"
        if not hit and self.llm_on:
            prompt = ("For EACH alert below, give a short assessment that uses the whole day's context (earlier "
                      "sightings, related alerts, timing) and one concrete recommended action. Also rank urgency 1-5 "
                      "(1 = act now). Return JSON: [{\"alert_id\":..., \"assessment\":..., \"recommendation\":..., "
                      "\"priority\": int}].\n\n" + self._digest())
            try:
                hit = self.llm.generate(prompt, system="You are a senior security operations analyst.",
                                        json_mode=True, cache_key=key)
                source = "gemini"
            except LLMError:
                hit = None
        if not hit:
            return {}, "template"
        try:
            data = json.loads(hit)
            return {d["alert_id"]: d for d in data if "alert_id" in d}, source
        except (json.JSONDecodeError, TypeError):
            return {}, "template"

    # ------------------------------------------------------------ Q&A
    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        """Returns {"answer", "trace", "mode"}."""
        if self.llm_on:
            contents = []
            for h in (history or [])[-6:]:
                contents.append({"role": "user" if h["role"] == "user" else "model", "parts": [{"text": h["content"]}]})
            contents.append({"role": "user", "parts": [{"text": question}]})
            try:
                text, trace = self.llm.chat_with_tools(contents, TOOLS, self.dispatch, SYSTEM_QA)
                if text:
                    return {"answer": text, "trace": trace, "mode": f"gemini ({self.llm.active_model})"}
            except LLMError as e:
                fb = self.route(question)
                fb["answer"] += f"\n\n_(Gemini unavailable: {str(e)[:120]}; answered by offline router.)_"
                return fb
        return self.route(question)

    def route(self, q: str) -> dict:
        """Deterministic intent router used when no LLM is configured."""
        ql = q.lower()
        times = re.findall(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b", ql)
        times = [t for t in times if re.match(r"^\d{1,2}(:\d{2})?\s*(am|pm)?$", t.strip()) and (":" in t or "m" in t)]
        if not times and re.search(r"\bnight\b|overnight|after dark", ql):
            times = ["22:00", "05:59"]
        s = self.to_dt(times[0]) if times else None
        e = self.to_dt(times[1], end=True) if len(times) > 1 else (s + timedelta(minutes=59) if s else None)
        trace = []

        def call(name, **args):
            res = self.dispatch(name, args)
            trace.append({"tool": name, "args": args, "result_preview": str(res)[:200]})
            return res

        if re.search(r"summar|overview|what happened", ql) and not times:
            sent, _ = self.summary()
            return {"answer": sent, "trace": trace, "mode": "offline router"}
        if re.search(r"what (objects|things)|which objects|objects (were|in)|what did .* see", ql):
            ents = call("list_entities")
            groups: dict[str, list] = {}
            for x in ents:
                groups.setdefault(x["kind"], []).append(f"{x['label']} ({x['id']}, {len(x['visits'])} visit(s))")
            lines = [f"- **{k.title()}s:** " + "; ".join(v) for k, v in groups.items()]
            return {"answer": "Objects identified across the footage:\n" + "\n".join(lines), "trace": trace, "mode": "offline router"}
        if re.search(r"alert|incident|threat|danger|critical|urgent", ql):
            sev = "CRITICAL" if "critical" in ql else ("HIGH" if re.search(r"urgent|serious|high", ql) else None)
            al = call("list_alerts", min_severity=sev, start_time=times[0] if times else None,
                      end_time=times[1] if len(times) > 1 else None)
            if not al:
                return {"answer": "No alerts match that.", "trace": trace, "mode": "offline router"}
            lines = [f"- **{a['time']} [{a['severity']}]** {a['title']} → _{a['recommendation']}_" for a in al]
            return {"answer": f"{len(al)} alert(s):\n" + "\n".join(lines), "trace": trace, "mode": "offline router"}
        m = re.search(r"how many times|how often|visits?|entered", ql)
        obj_words = [w for w in re.findall(r"[a-z0-9\-]+", ql) if w in
                     ("truck", "trucks", "pickup", "f150", "f-150", "ford", "car", "cars", "vehicle", "vehicles", "van",
                      "person", "people", "persons", "smoke", "fire", "fox", "animal", "animals", "tesla", "hilux",
                      "blue", "white", "grey", "red", "black", "sedan", "intruder")]
        if obj_words:
            obj = " ".join(dict.fromkeys(obj_words))
            if m:
                ents = [x for x in call("list_entities") if all(
                    w in (x["label"].lower().replace("-", "") + " " + x["kind"]) or w in ("truck", "trucks", "pickup", "vehicle", "vehicles", "car", "cars")
                    for w in obj_words if w not in ("person", "people", "persons"))]
                ents = [x for x in ents if x["kind"] == ("person" if re.search(r"person|people", obj) else "vehicle")] or ents
                lines = [f"- {x['label']} ({x['id']}): {len(x['visits'])} visit(s) at {', '.join(x['visits'])}" for x in ents]
                return {"answer": "\n".join(lines) or "No matching entity.", "trace": trace, "mode": "offline router"}
            evs = call("object_events", object=obj, start_time=times[0] if times else None,
                       end_time=times[1] if len(times) > 1 else None)
            if not evs["count"]:
                return {"answer": f"No '{obj}' events found.", "trace": trace, "mode": "offline router"}
            lines = [f"- **{x['from']}–{x['to']}** {x['label']} at {C.zone_label(x['zone'])} "
                     f"({x['frames']} frames, from frame {x['first_frame']}; {', '.join(x['actions']) or 'seen'})"
                     for x in evs["events"]]
            return {"answer": f"{evs['count']} '{obj}' event(s):\n" + "\n".join(lines), "trace": trace, "mode": "offline router"}
        if times:
            logs = call("activity_log", start_time=s.strftime("%H:%M"), end_time=e.strftime("%H:%M"))
            return {"answer": "\n".join(f"- {l}" for l in logs[:25]) or "Nothing logged in that window.",
                    "trace": trace, "mode": "offline router"}
        res = call("search_frames", text=q, limit=10)
        if res["count"]:
            lines = [f"- frame {f['frame_id']} {f['time']} ({f['zone']}): {f['description']}" for f in res["frames"]]
            return {"answer": "Closest matching frames:\n" + "\n".join(lines), "trace": trace, "mode": "offline router"}
        return {"answer": "I couldn't map that question offline. Try: 'show all truck events', 'what objects were in the "
                          "video?', 'alerts after 23:00', 'how many times did the blue F150 visit?'",
                "trace": trace, "mode": "offline router"}
