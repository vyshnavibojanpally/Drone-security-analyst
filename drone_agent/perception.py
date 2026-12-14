"""Perception: free-text frame description -> structured Detections.

This is the text adapter. A vision adapter (VLM on real frames) would emit the same Detection schema,
so nothing downstream changes. It is deliberately deterministic: it is unit-tested against paraphrases
("F-150", "Ford pickup", "individual in a dark hoodie") and runs with no network access.

Approach: split the description into clauses (';'), then sub-phrases (','). Each sub-phrase that names
an object creates a detection; a sub-phrase with no object noun ("using a phone light") enriches the
previous detection.
"""
from __future__ import annotations

import re

from . import config as C
from .models import Detection, Frame

COLORS = ["white", "black", "grey", "gray", "silver", "red", "blue", "green", "yellow", "orange", "brown", "dark"]

# make -> {model alias: canonical model}
MODELS = {
    "Ford": {"f150": "F150", "f-150": "F150", "f 150": "F150", "ranger": "Ranger", "transit": "Transit"},
    "Tesla": {"model 3": "Model 3", "model y": "Model Y"},
    "Toyota": {"hilux": "Hilux", "camry": "Camry", "corolla": "Corolla"},
    "Honda": {"civic": "Civic", "accord": "Accord"},
    "Mercedes": {"sprinter": "Sprinter"},
}
MODEL_CLASS = {"F150": "pickup", "Ranger": "pickup", "Hilux": "pickup", "Transit": "van", "Sprinter": "van",
               "Model 3": "sedan", "Model Y": "suv", "Camry": "sedan", "Corolla": "sedan", "Civic": "sedan",
               "Accord": "sedan"}

VEHICLE_WORDS = [  # (regex, class) - order matters: more specific first
    (r"pick-?up(?: truck)?", "pickup"), (r"\btruck\b", "truck"), (r"\bvan\b", "van"), (r"\bsuv\b", "suv"),
    (r"\bsedan\b", "sedan"), (r"\bhatchback\b", "car"), (r"\bcar\b", "car"), (r"\bvehicle\b", "vehicle"),
    (r"motor(?:cycle|bike)", "motorcycle"), (r"\bbi(?:cycle|ke)\b", "bicycle"),
]
PERSON_RE = re.compile(r"\b(person|people|persons|man|men|woman|women|individuals?|figure|someone|worker|"
                       r"staff member|intruders?|driver|pedestrian|guard|courier)\b")
COUNT_RE = re.compile(r"\b(two|three|four|2|3|4|several|a group of)\s+(people|persons|individuals|men|women|figures|intruders)\b")
COUNT_WORDS = {"two": 2, "three": 3, "four": 4, "2": 2, "3": 3, "4": 4, "several": 3, "a group of": 3}
ANIMAL_RE = re.compile(r"\b(fox|dog|cat|deer|animal|bird)\b")

ACTIONS = [  # (regex, canonical action)
    (r"\benter(?:s|ing|ed)?\b|\bcoming in\b|\bpulling in\b", "entering"),
    (r"\bexit(?:s|ing|ed)?\b|\bleaving\b|\bdriving out\b", "exiting"),
    (r"\bparked\b|\bstationary\b|\bstopped\b|\bwaiting\b", "parked"),
    (r"\bdriv(?:e|es|ing)\b", "driving"),
    (r"\bwalk(?:s|ing)?\b", "walking"), (r"\brun(?:s|ning)?\b", "running"),
    (r"\bstand(?:s|ing)?\b|\bstanding still\b", "standing"),
    (r"\bloiter(?:s|ing)?\b|\blinger(?:s|ing)?\b|\bhanging around\b", "lingering"),
    (r"\bpeer(?:s|ing)?\b|\blooking through\b|\bcheck(?:ing)? the (?:lock|door)\b", "inspecting"),
    (r"\bclimb(?:s|ing)?\b|\bscal(?:e|es|ing)\b|\bjump(?:s|ing)? (?:over|the fence)\b", "climbing"),
    (r"\blying\b|\bcollapsed\b|\bmotionless\b|\bnot moving\b|\bon the ground\b", "down"),
    (r"\bcarry(?:ing)?\b|\bhanding over\b", "carrying"),
    (r"\bmoving pallets\b|\bworking\b|\bunloading\b|\bloading\b(?! bay)", "working"),
    (r"\bcrouch(?:es|ing)?\b|\bhiding\b", "crouching"),
]
PERSON_ATTRS = [
    (r"dark hoodie|hoodie", "dark hoodie"), (r"dark clothing|black clothing|dressed in black", "dark clothing"),
    (r"hi-?vis|high-vis|reflective vest", "hi-vis vest"), (r"\buniform\b", "uniform"), (r"\bmask\b|balaclava", "face covered"),
    (r"\bladder\b", "carrying ladder"), (r"\bbags?\b", "carrying bag"), (r"\bpackage\b|\bparcel\b", "carrying package"),
    (r"\btools?\b|crowbar|bolt cutters", "carrying tools"), (r"phone light|flashlight|torch", "using light"),
]
VEHICLE_ATTRS = [
    (r"headlights off|lights off|no lights|without lights", "headlights off"),
    (r"engine running|idling", "engine running"), (r"\bdelivery\b", "delivery"),
]
# Text mentions of a place. Used when the describer names it; otherwise telemetry decides the zone.
ZONE_WORDS = [
    (r"\bmain gate\b|\bgate\b", "MAIN_GATE"), (r"\bdriveway\b", "DRIVEWAY"), (r"\bgarage\b", "GARAGE"),
    (r"\bwarehouse\b|\bloading bay\b", "WAREHOUSE"), (r"\bparking\b|\bbay\b|\bparking lot\b", "PARKING"),
    (r"\bbackyard\b|\blawn\b", "BACKYARD"), (r"\bnorth fence\b", "PERIMETER_N"), (r"\beast fence\b", "PERIMETER_E"),
]
NEGATION_RE = re.compile(r"^\s*(no|empty)\b|\bnothing\b|\bnobody\b|\bno (vehicles?|people|one|activity|movement)\b|\bclear\b")
NOISE_RE = re.compile(r"scene unclear|glare|adjusting exposure|lens (?:flare|obstructed)")


def _match_all(patterns, text) -> list[str]:
    out = []
    for pat, canon in patterns:
        if re.search(pat, text) and canon not in out:
            out.append(canon)
    return out


def _vehicle(part: str):
    color = next((c for c in COLORS if re.search(rf"\b{c}\b", part)), None)
    if color == "gray":
        color = "grey"
    make = model = None
    for mk, aliases in MODELS.items():
        for alias, canon in aliases.items():
            if alias in part:
                make, model = mk, canon
                break
        if model:
            break
    if not make:
        make = next((mk for mk in MODELS if re.search(rf"\b{mk.lower()}\b", part)), None)
    cls = next((c for pat, c in VEHICLE_WORDS if re.search(pat, part)), None)
    if model:
        cls = MODEL_CLASS.get(model, cls)
    elif cls == "truck" and make == "Ford":
        cls = "pickup"
    if not (cls or make):
        return None
    return {"color": color, "make": make, "model": model, "cls": cls or "vehicle"}


def text_zone(text: str) -> str | None:
    for pat, zone in ZONE_WORDS:
        if re.search(pat, text):
            return zone
    return None


def perceive(frame: Frame) -> list[Detection]:
    desc = frame.description.strip()
    low = desc.lower()
    dets: list[Detection] = []
    if NOISE_RE.search(low):
        return dets
    quality = frame.quality * (0.6 if "shaky" in low or "blurr" in low else 1.0)

    for clause in [c.strip() for c in low.split(";") if c.strip()]:
        if "shaky" in clause and not PERSON_RE.search(clause) and not _vehicle(clause):
            continue
        clause_zone = text_zone(clause) or frame.zone

        # --- scene conditions ---
        if re.search(r"\bsmoke\b|\bflames?\b|\bfire\b", clause):
            cls = "fire" if re.search(r"flames?|fire\b", clause) else "smoke"
            dets.append(Detection(frame.frame_id, frame.ts, "condition", cls, clause_zone,
                                  confidence=0.9 * quality, text=clause))
            continue
        if re.search(r"gate (?:left |standing |is |wide )?open|open gate", clause):
            dets.append(Detection(frame.frame_id, frame.ts, "condition", "gate_open", "MAIN_GATE",
                                  confidence=0.85 * quality, text=clause))
            continue
        if NEGATION_RE.search(clause) and not COUNT_RE.search(clause):
            # "parking lot empty", "no vehicles", "area clear" -> nothing to detect
            if not re.search(r"\b(parked|entering|standing|walking|climbing)\b", clause):
                continue

        last: Detection | None = None
        for part in [p.strip() for p in re.split(r",|\bwhile\b|\bas\b", clause) if p.strip()]:
            actions = _match_all(ACTIONS, part)
            animal = ANIMAL_RE.search(part)
            veh = None if animal else _vehicle(part)
            person = PERSON_RE.search(part)
            made = []
            if animal and last is not None and last.kind == "animal":
                if animal.group(1) != "animal":          # "small animal, looks like a fox"
                    last.cls = animal.group(1)
                last.actions.extend(a for a in actions if a not in last.actions)
                continue
            if animal:
                made.append(Detection(frame.frame_id, frame.ts, "animal", animal.group(1), clause_zone,
                                      actions=actions, confidence=0.7 * quality, text=part))
            if veh:
                spec = 0.9 if veh["model"] else (0.8 if veh["make"] else 0.7)
                made.append(Detection(frame.frame_id, frame.ts, "vehicle", veh["cls"], clause_zone,
                                      color=veh["color"], make=veh["make"], model=veh["model"],
                                      actions=[a for a in actions if a in ("entering", "exiting", "parked", "driving")],
                                      attributes=_match_all(VEHICLE_ATTRS, part), confidence=spec * quality, text=part))
            if person:
                cm = COUNT_RE.search(part)
                count = COUNT_WORDS.get(cm.group(1), 1) if cm else (2 if person.group(1) in ("people", "men", "women", "intruders") else 1)
                p_actions = [a for a in actions if a not in ("parked", "driving")]
                made.append(Detection(frame.frame_id, frame.ts, "person", "person", clause_zone,
                                      actions=p_actions, attributes=_match_all(PERSON_ATTRS, part), count=count,
                                      confidence=0.8 * quality, text=part))
            if made:
                dets.extend(made)
                last = made[-1]
            elif last is not None:
                # modifier phrase: "using a phone light", "headlights off", "carrying a bag"
                if last.kind == "vehicle":
                    actions = [a for a in actions if a in ("entering", "exiting", "parked", "driving")]
                for a in actions:
                    if a not in last.actions:
                        last.actions.append(a)
                attrs = _match_all(PERSON_ATTRS if last.kind == "person" else VEHICLE_ATTRS, part)
                last.attributes.extend(a for a in attrs if a not in last.attributes)
                last.text += ", " + part
        # vehicle attribute phrases that live in the same clause ("entering with headlights off")
        for d in dets:
            if d.kind == "vehicle" and d.text in clause:
                for a in _match_all(VEHICLE_ATTRS, clause):
                    if a not in d.attributes:
                        d.attributes.append(a)
    return dets
