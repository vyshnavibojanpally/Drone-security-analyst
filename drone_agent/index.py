"""Frame-by-frame index in SQLite.

Tables: frames (+ FTS5 full-text over descriptions), detections, entities, alerts, logs, telemetry.
Indexed on time, object class/kind, zone and entity so the three query shapes the brief asks for are
cheap: by time range, by object ("show all truck events"), and free text.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from .models import Alert, Detection, Entity, Frame, LogEntry, TelemetryPoint

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
  frame_id INTEGER PRIMARY KEY, ts TEXT NOT NULL, mission_id TEXT, zone TEXT, description TEXT,
  quality REAL, alt REAL, battery REAL, wind REAL, x REAL, y REAL);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(description, content='frames', content_rowid='frame_id');
CREATE TABLE IF NOT EXISTS detections (
  id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, ts TEXT, kind TEXT, cls TEXT, label TEXT,
  color TEXT, make TEXT, model TEXT, zone TEXT, actions TEXT, attributes TEXT, count INTEGER,
  confidence REAL, entity_id TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS entities (
  entity_id TEXT PRIMARY KEY, kind TEXT, label TEXT, registered INTEGER, owner TEXT,
  first_seen TEXT, last_seen TEXT, visit_count INTEGER, sightings INTEGER, json TEXT);
CREATE TABLE IF NOT EXISTS alerts (
  alert_id TEXT PRIMARY KEY, ts TEXT, rule_id TEXT, severity TEXT, category TEXT, title TEXT,
  zone TEXT, entity_id TEXT, json TEXT);
CREATE TABLE IF NOT EXISTS logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, frame_id INTEGER, kind TEXT, message TEXT, zone TEXT, entity_id TEXT);
CREATE TABLE IF NOT EXISTS telemetry (
  ts TEXT, mission_id TEXT, state TEXT, x REAL, y REAL, alt REAL, battery REAL, wind REAL,
  gps_sats INTEGER, rssi INTEGER, zone TEXT);
CREATE INDEX IF NOT EXISTS ix_frames_ts ON frames(ts);
CREATE INDEX IF NOT EXISTS ix_det_ts ON detections(ts);
CREATE INDEX IF NOT EXISTS ix_det_cls ON detections(cls);
CREATE INDEX IF NOT EXISTS ix_det_kind ON detections(kind);
CREATE INDEX IF NOT EXISTS ix_det_zone ON detections(zone);
CREATE INDEX IF NOT EXISTS ix_det_entity ON detections(entity_id);
CREATE INDEX IF NOT EXISTS ix_tel_ts ON telemetry(ts);
"""

# query word -> (column, values). Lets "truck" find pickups, "people" find persons, etc.
OBJECT_SYNONYMS = {
    "truck": ("cls", ["pickup", "truck"]), "trucks": ("cls", ["pickup", "truck"]),
    "pickup": ("cls", ["pickup"]), "pickups": ("cls", ["pickup"]),
    "car": ("kind", ["vehicle"]), "cars": ("kind", ["vehicle"]),
    "vehicle": ("kind", ["vehicle"]), "vehicles": ("kind", ["vehicle"]),
    "sedan": ("cls", ["sedan", "car"]), "van": ("cls", ["van"]), "vans": ("cls", ["van"]), "suv": ("cls", ["suv"]),
    "person": ("kind", ["person"]), "people": ("kind", ["person"]), "persons": ("kind", ["person"]),
    "human": ("kind", ["person"]), "humans": ("kind", ["person"]), "intruder": ("kind", ["person"]),
    "animal": ("kind", ["animal"]), "animals": ("kind", ["animal"]), "fox": ("cls", ["fox"]),
    "smoke": ("cls", ["smoke", "fire"]), "fire": ("cls", ["smoke", "fire"]), "gate": ("cls", ["gate_open"]),
}


class FrameIndex:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            Path(self.path).unlink(missing_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ----------------------------------------------------------- writes
    def add_frame(self, f: Frame):
        t = f.telemetry
        self.db.execute("INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (f.frame_id, f.ts.isoformat(), f.mission_id, f.zone, f.description, f.quality,
                         t.alt_agl_m if t else None, t.battery_pct if t else None, t.wind_mps if t else None,
                         t.x if t else None, t.y if t else None))
        self.db.execute("INSERT INTO frames_fts(rowid, description) VALUES (?,?)", (f.frame_id, f.description))

    def add_detection(self, d: Detection):
        self.db.execute(
            "INSERT INTO detections (frame_id, ts, kind, cls, label, color, make, model, zone, actions, attributes, "
            "count, confidence, entity_id, text) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (d.frame_id, d.ts.isoformat(), d.kind, d.cls, d.label, d.color, d.make, d.model, d.zone,
             ",".join(d.actions), ",".join(d.attributes), d.count, d.confidence, d.entity_id, d.text))

    def add_telemetry_batch(self, pts: list[TelemetryPoint]):
        self.db.executemany("INSERT INTO telemetry VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            [(p.ts.isoformat(), p.mission_id, p.state, p.x, p.y, p.alt_agl_m, p.battery_pct,
                              p.wind_mps, p.gps_sats, p.link_rssi, p.zone) for p in pts])

    def add_alert(self, a: Alert):
        self.db.execute("INSERT OR REPLACE INTO alerts VALUES (?,?,?,?,?,?,?,?,?)",
                        (a.alert_id, a.ts.isoformat(), a.rule_id, a.severity, a.category, a.title, a.zone,
                         a.entity_id, json.dumps(a.to_dict())))

    def add_log(self, l: LogEntry):
        self.db.execute("INSERT INTO logs (ts, frame_id, kind, message, zone, entity_id) VALUES (?,?,?,?,?,?)",
                        (l.ts.isoformat(), l.frame_id, l.kind, l.message, l.zone, l.entity_id))

    def upsert_entities(self, entities: list[Entity]):
        self.db.executemany("INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,?,?,?)",
                            [(e.entity_id, e.kind, e.label, int(e.registered), e.owner, e.first_seen.isoformat(),
                              e.last_seen.isoformat(), len(e.visits), e.sightings, json.dumps(e.to_dict()))
                             for e in entities])

    def commit(self):
        self.db.commit()

    # ----------------------------------------------------------- reads
    def query_frames(self, start: datetime | None = None, end: datetime | None = None, obj: str | None = None,
                     zone: str | None = None, text: str | None = None, entity_id: str | None = None,
                     only_with_detections: bool = False, limit: int = 500) -> list[dict]:
        """Frames matching all given filters, each with its detections attached."""
        where, args = [], []
        if start:
            where.append("f.ts >= ?"); args.append(start.isoformat())
        if end:
            where.append("f.ts <= ?"); args.append(end.isoformat())
        if zone:
            where.append("f.zone = ?"); args.append(zone)
        if obj:
            cond, oargs = self._object_condition(obj)
            where.append(f"f.frame_id IN (SELECT frame_id FROM detections d WHERE {cond})"); args += oargs
        if entity_id:
            where.append("f.frame_id IN (SELECT frame_id FROM detections WHERE entity_id = ?)"); args.append(entity_id)
        if only_with_detections:
            where.append("f.frame_id IN (SELECT frame_id FROM detections)")
        if text:
            q = " OR ".join(f'"{w}"*' for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1)
            if q:
                where.append("f.frame_id IN (SELECT rowid FROM frames_fts WHERE frames_fts MATCH ?)"); args.append(q)
        sql = "SELECT f.* FROM frames f" + (" WHERE " + " AND ".join(where) if where else "") + \
              " ORDER BY f.ts LIMIT ?"
        rows = [dict(r) for r in self.db.execute(sql, args + [limit])]
        if rows:
            ids = [r["frame_id"] for r in rows]
            dets: dict[int, list] = {}
            for d in self.db.execute(f"SELECT * FROM detections WHERE frame_id IN ({','.join('?' * len(ids))})", ids):
                dets.setdefault(d["frame_id"], []).append(dict(d))
            for r in rows:
                r["detections"] = dets.get(r["frame_id"], [])
        return rows

    def _object_condition(self, obj: str) -> tuple[str, list]:
        """Turn 'blue truck' / 'F150' / 'people' into a SQL condition on detections d."""
        conds, args = [], []
        for w in re.findall(r"[a-z0-9\-]+", obj.lower()):
            if w in OBJECT_SYNONYMS:
                col, vals = OBJECT_SYNONYMS[w]
                conds.append(f"d.{col} IN ({','.join('?' * len(vals))})"); args += vals
            else:
                conds.append("(lower(d.label) LIKE ? OR lower(d.color) = ? OR lower(d.make) = ? "
                             "OR replace(lower(d.model),'-','') = replace(?,'-',''))")
                args += [f"%{w}%", w, w, w]
        return (" AND ".join(conds) or "1=1"), args

    def object_events(self, obj: str, start: datetime | None = None, end: datetime | None = None) -> list[dict]:
        """'Show all truck events': detections grouped into events per entity (contiguous sightings)."""
        cond, args = self._object_condition(obj)
        where = [cond]
        if start:
            where.append("d.ts >= ?"); args.append(start.isoformat())
        if end:
            where.append("d.ts <= ?"); args.append(end.isoformat())
        rows = [dict(r) for r in self.db.execute(
            f"SELECT d.* FROM detections d WHERE {' AND '.join(where)} ORDER BY d.ts", args)]
        labels = {r["entity_id"]: r["label"] for r in self.db.execute("SELECT entity_id, label FROM entities")}
        for r in rows:   # memory knows more than any single frame ("blue Ford" -> "blue Ford F150")
            r["label"] = labels.get(r["entity_id"], r["label"])
        events: list[dict] = []
        open_ev: dict[str, dict] = {}
        for r in rows:
            key = r["entity_id"] or f"{r['label']}|{r['zone']}"
            ts = datetime.fromisoformat(r["ts"])
            ev = open_ev.get(key)
            if ev and (ts - ev["_last"]) <= timedelta(minutes=3) and ev["zone"] == r["zone"]:
                ev["end"] = r["ts"]; ev["_last"] = ts; ev["frames"].append(r["frame_id"])
                for a in (r["actions"] or "").split(","):
                    if a and a not in ev["actions"]:
                        ev["actions"].append(a)
            else:
                ev = {"entity_id": r["entity_id"], "label": r["label"], "zone": r["zone"], "start": r["ts"],
                      "end": r["ts"], "_last": ts, "frames": [r["frame_id"]],
                      "actions": [a for a in (r["actions"] or "").split(",") if a]}
                open_ev[key] = ev
                events.append(ev)
        for ev in events:
            ev.pop("_last", None)
        return events

    def alerts(self, min_severity: str | None = None, start: datetime | None = None, end: datetime | None = None) -> list[dict]:
        from .config import SEVERITY_ORDER
        rows = [json.loads(r["json"]) for r in self.db.execute("SELECT json FROM alerts ORDER BY ts")]
        if min_severity:
            rows = [r for r in rows if SEVERITY_ORDER[r["severity"]] >= SEVERITY_ORDER[min_severity.upper()]]
        if start:
            rows = [r for r in rows if r["ts"] >= start.isoformat()]
        if end:
            rows = [r for r in rows if r["ts"] <= end.isoformat()]
        return rows

    def entities(self, kind: str | None = None) -> list[dict]:
        sql, args = "SELECT json FROM entities", []
        if kind:
            sql += " WHERE kind = ?"; args.append(kind)
        return [json.loads(r["json"]) for r in self.db.execute(sql + " ORDER BY first_seen", args)]

    def logs(self, start: datetime | None = None, end: datetime | None = None) -> list[dict]:
        where, args = [], []
        if start:
            where.append("ts >= ?"); args.append(start.isoformat())
        if end:
            where.append("ts <= ?"); args.append(end.isoformat())
        sql = "SELECT * FROM logs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts, id"
        return [dict(r) for r in self.db.execute(sql, args)]

    def telemetry(self, start: datetime | None = None, end: datetime | None = None) -> list[dict]:
        where, args = [], []
        if start:
            where.append("ts >= ?"); args.append(start.isoformat())
        if end:
            where.append("ts <= ?"); args.append(end.isoformat())
        sql = "SELECT * FROM telemetry" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts"
        return [dict(r) for r in self.db.execute(sql, args)]

    def stats(self) -> dict:
        one = lambda q: self.db.execute(q).fetchone()[0]  # noqa: E731
        return {
            "frames": one("SELECT COUNT(*) FROM frames"),
            "detections": one("SELECT COUNT(*) FROM detections"),
            "entities": one("SELECT COUNT(*) FROM entities"),
            "alerts": one("SELECT COUNT(*) FROM alerts"),
            "missions": one("SELECT COUNT(DISTINCT mission_id) FROM frames"),
            "telemetry_points": one("SELECT COUNT(*) FROM telemetry"),
            "by_kind": {r[0]: r[1] for r in self.db.execute("SELECT kind, COUNT(*) FROM detections GROUP BY kind")},
            "by_severity": {r[0]: r[1] for r in self.db.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity")},
        }
