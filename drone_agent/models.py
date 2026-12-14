"""Typed records that flow through the pipeline. One schema regardless of input source."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime


@dataclass
class TelemetryPoint:
    ts: datetime
    drone_id: str
    mission_id: str | None
    state: str                 # DOCKED | TAKEOFF | PATROL | HOVER | RTH | LANDING
    x: float
    y: float
    alt_agl_m: float
    heading_deg: float
    speed_mps: float
    gimbal_pitch: float
    battery_pct: float
    wind_mps: float
    gps_sats: int
    link_rssi: int
    zone: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ts"] = self.ts.isoformat()
        return d


@dataclass
class Frame:
    frame_id: int
    ts: datetime
    mission_id: str | None
    description: str
    # filled in by the aligner
    zone: str | None = None
    telemetry: TelemetryPoint | None = None
    quality: float = 1.0       # 0..1, lowered by wind / altitude / weak link

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id, "ts": self.ts.isoformat(), "mission_id": self.mission_id,
            "description": self.description, "zone": self.zone, "quality": round(self.quality, 2),
        }


@dataclass
class Detection:
    frame_id: int
    ts: datetime
    kind: str                  # vehicle | person | animal | condition
    cls: str                   # pickup, sedan, person, smoke, gate_open ...
    zone: str | None
    color: str | None = None
    make: str | None = None
    model: str | None = None
    actions: list[str] = field(default_factory=list)
    attributes: list[str] = field(default_factory=list)  # hoodie, hi-vis, headlights off, carrying ladder ...
    count: int = 1
    confidence: float = 0.8
    text: str = ""             # the clause this detection was parsed from
    entity_id: str | None = None

    @property
    def label(self) -> str:
        """Human label, e.g. 'blue Ford F150' or 'person in dark hoodie'."""
        if self.kind == "vehicle":
            parts = [self.color, self.make, self.model] if self.make else [self.color, self.cls]
            return " ".join(p for p in parts if p) or "vehicle"
        if self.kind == "person":
            base = "person" if self.count == 1 else f"{self.count} people"
            wear = [a for a in self.attributes if a not in ("carrying ladder", "carrying bag", "carrying package", "carrying tools")]
            return f"{base} in {wear[0]}" if wear else base
        return self.cls.replace("_", " ")

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id, "ts": self.ts.isoformat(), "kind": self.kind, "cls": self.cls,
            "zone": self.zone, "color": self.color, "make": self.make, "model": self.model,
            "actions": self.actions, "attributes": self.attributes, "count": self.count,
            "confidence": round(self.confidence, 2), "label": self.label, "text": self.text,
            "entity_id": self.entity_id,
        }


@dataclass
class Entity:
    entity_id: str
    kind: str
    label: str
    signature: str
    first_seen: datetime
    last_seen: datetime
    registered: bool = False
    owner: str | None = None
    visits: list[dict] = field(default_factory=list)      # {"start","end","zones":[...]}
    sightings: int = 0
    zones: list[str] = field(default_factory=list)
    frame_ids: list[int] = field(default_factory=list)
    # current stay (used for loitering): zone + since when stationary there
    stay_zone: str | None = None
    stay_start: datetime | None = None

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id, "kind": self.kind, "label": self.label,
            "first_seen": self.first_seen.isoformat(), "last_seen": self.last_seen.isoformat(),
            "registered": self.registered, "owner": self.owner, "visit_count": len(self.visits),
            "visits": [{"start": v["start"].isoformat(), "end": v["end"].isoformat(), "zones": v["zones"]}
                       for v in self.visits],
            "sightings": self.sightings, "zones": self.zones, "frame_ids": self.frame_ids,
        }


@dataclass
class Alert:
    alert_id: str
    ts: datetime
    rule_id: str
    severity: str              # INFO | LOW | MEDIUM | HIGH | CRITICAL
    category: str              # security | safety | operations
    title: str                 # "Person loitering at main gate, 00:01."
    zone: str | None
    entity_id: str | None
    frame_ids: list[int]
    evidence: list[str]
    recommendation: str
    context: str = ""          # history the agent used (e.g. earlier visits)
    ai_assessment: str | None = None   # filled by the LLM layer when available

    def to_dict(self) -> dict:
        return {
            "alert_id": self.alert_id, "ts": self.ts.isoformat(), "rule_id": self.rule_id,
            "severity": self.severity, "category": self.category, "title": self.title,
            "zone": self.zone, "entity_id": self.entity_id, "frame_ids": self.frame_ids,
            "evidence": self.evidence, "recommendation": self.recommendation, "context": self.context,
            "ai_assessment": self.ai_assessment,
        }


@dataclass
class LogEntry:
    ts: datetime
    frame_id: int | None
    kind: str
    message: str               # "Blue Ford F150 spotted at garage, 12:00."
    zone: str | None
    entity_id: str | None = None

    def to_dict(self) -> dict:
        return {"ts": self.ts.isoformat(), "frame_id": self.frame_id, "kind": self.kind,
                "message": self.message, "zone": self.zone, "entity_id": self.entity_id}
