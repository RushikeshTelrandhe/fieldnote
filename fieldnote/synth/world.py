"""Ground truth for the synthetic HVAC contractor.

Everything downstream (PDF manuals, job-site photos, support-call audio, the
eval set) is rendered from this one seeded object, so every eval answer has an
exact source of truth and we know precisely which modality holds each fact.

Facts are split deliberately:
  * text facts   -> printed as prose in the manual (PDF text layer)
  * visual facts -> exist ONLY as pixels: chart curves, scanned tables, wiring
                    diagrams, gauge needles, nameplates, failed-part photos
  * audio facts  -> exist ONLY in support-call recordings
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

MANUFACTURERS = [
    ("Kestrel Climate Systems", "KR"),
    ("Polar Ridge Mechanical", "PR"),
    ("Brightaire Industries", "BA"),
    ("Tamarack Air", "TA"),
    ("Northwind Comfort", "NW"),
]

REFRIGERANTS = {
    # refrigerant: (HPS cutout options psig, LPS cutout options psig)
    "R-410A": ([610, 630, 650], [50, 55, 60]),
    "R-454B": ([600, 615, 625], [40, 45, 50]),
    "R-32": ([620, 640], [45, 50]),
}

FAULT_POOL = [
    "High pressure switch open (auto reset)",
    "High pressure lockout - 3 trips in 1 hour",
    "Low pressure switch open",
    "Low pressure lockout - 3 trips in 1 hour",
    "Outdoor coil temperature sensor open",
    "Outdoor coil temperature sensor shorted",
    "Discharge temperature above 275 F",
    "Supply air sensor fault",
    "Return air sensor fault",
    "Condenser fan motor feedback lost",
    "Indoor blower RPM out of range",
    "Compressor short-cycle protection active",
    "Phase loss or reversal detected",
    "Low line voltage (below 187 VAC)",
    "Economizer actuator not responding",
    "Condensate overflow switch open",
    "Refrigerant leak detector alarm",
    "Communication lost with thermostat",
    "Gas valve energized without call",
    "Flame rollout switch open",
    "Freeze protection (evap coil below 30 F)",
    "Smoke detector shutdown",
    "Control board EEPROM error",
    "Compressor contactor welded",
]

WIRE_COLORS = ["RED", "BLK", "BLU", "YEL", "VIO", "ORN", "BRN", "WHT", "GRY", "PNK"]
WIRED_COMPONENTS = ["HPS", "LPS", "CFM", "CCH", "OAT", "DTS"]
COMPONENT_NAMES = {
    "HPS": "high pressure switch",
    "LPS": "low pressure switch",
    "CFM": "condenser fan motor",
    "CCH": "crankcase heater",
    "OAT": "outdoor air temperature sensor",
    "DTS": "discharge temperature sensor",
}

FAILED_PARTS = {
    "capacitor": "run capacitor (bulged / leaking)",
    "contactor": "compressor contactor (burnt, pitted contacts)",
    "fan_blade": "condenser fan blade (cracked / missing section)",
    "iced_coil": "evaporator coil iced over",
    "dirty_coil": "condenser coil fouled with debris",
    "oil_stain": "oil stain at brazed joint (refrigerant leak)",
}

SITES = [
    "Harbor Point Medical",
    "Ridgeview Distribution Center",
    "Lakeside Elementary",
    "Copperline Office Park",
    "St. Anselm Parish Hall",
    "Midtown Cold Storage",
]

TECHS = ["J. Alvarez", "M. Okafor", "R. Chen", "D. Kowalski", "S. Patel", "T. Nguyen",
         "L. Brooks", "K. Ivanova", "P. Mensah", "A. Haddad"]


@dataclass
class Model:
    model_id: str
    manufacturer: str
    prefix: str
    tons: float
    refrigerant: str
    voltage: str
    # --- text facts (printed as prose) ---
    hps_cutout: int
    hps_reset: int
    lps_cutout: int
    factory_charge_lb: float
    min_ambient_f: int
    crankcase_w: int
    filter_size: str
    mocp_a: int
    # --- visual facts ---
    discharge_coef: list[float]                     # P = a + b*(T-65) + c*(T-65)^2 at RA 75F
    superheat_coef: list[float]                     # SH = s0 + s1*(WB-50) - s2*(DB-75)
    fan_taps: dict[str, list[float]]                # tap -> [cfm_at_0, slope]
    fault_codes: dict[str, str]                     # code -> meaning (scanned table)
    wire_colors: dict[str, str]                     # component -> wire color abbreviation
    pages: dict[str, int] = field(default_factory=dict)  # figure key -> page number (set by renderer)

    # Chart physics, kept in one place so renderer and eval agree exactly.
    def discharge_psig(self, ambient_f: float, return_air_f: float = 75) -> float:
        a, b, c = self.discharge_coef
        x = ambient_f - 65
        return a + b * x + c * x * x + 2.2 * (return_air_f - 75)

    def target_superheat(self, indoor_wb: float, outdoor_db: float) -> float:
        s0, s1, s2 = self.superheat_coef
        return max(0.0, s0 + s1 * (indoor_wb - 50) - s2 * (outdoor_db - 75))

    def fan_cfm(self, tap: str, esp_inwc: float) -> float:
        c0, k = self.fan_taps[tap]
        return c0 - k * esp_inwc * esp_inwc


@dataclass
class Unit:
    unit_no: int
    site: str
    model_id: str
    roof_location: str
    serial: str          # visual only (nameplate photo); NOT in assets.csv
    mfg_date: str        # visual only (nameplate photo)


@dataclass
class Photo:
    photo_id: str
    unit_no: int
    kind: str            # gauge | nameplate | failed_part (truth only, never ingested)
    taken_at: str
    uploaded_by: str
    note: str            # what the tech typed in the field app (ingested)
    params: dict


@dataclass
class Call:
    call_id: str
    date: str
    tech: str
    model_id: str
    unit_no: int | None
    turns: list[tuple[str, str]]   # (speaker, text); speaker in {"tech", "support"}
    facts: dict                    # audio-only facts (truth)


@dataclass
class World:
    seed: int
    models: list[Model]
    units: list[Unit]
    photos: list[Photo]
    calls: list[Call]

    def model(self, model_id: str) -> Model:
        return next(m for m in self.models if m.model_id == model_id)

    def unit(self, unit_no: int) -> Unit:
        return next(u for u in self.units if u.unit_no == unit_no)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_json(s: str) -> "World":
        d = json.loads(s)
        return World(
            seed=d["seed"],
            models=[Model(**m) for m in d["models"]],
            units=[Unit(**u) for u in d["units"]],
            photos=[Photo(**p) for p in d["photos"]],
            calls=[Call(**{**c, "turns": [tuple(t) for t in c["turns"]]}) for c in d["calls"]],
        )


def _serial(rng: random.Random, prefix: str) -> str:
    return f"{prefix}{rng.randint(10, 26)}{rng.choice('ABCDEFGHJK')}{rng.randint(100000, 999999)}"


def build_world(seed: int = 7, n_models: int = 40, n_units: int = 40,
                n_photos: int = 600, n_calls: int = 24) -> World:
    rng = random.Random(seed)

    models: list[Model] = []
    used_ids: set[str] = set()
    for i in range(n_models):
        mfr, prefix = MANUFACTURERS[i % len(MANUFACTURERS)]
        tons = rng.choice([3, 4, 5, 6, 7.5, 8.5, 10, 12.5, 15, 20, 25])
        while True:
            mid = f"{prefix}-{rng.choice(['RTU', 'PKG', 'RH', 'KC'])}{int(tons * 12):03d}{rng.choice('ABCDEFGH')}"
            if mid not in used_ids:
                used_ids.add(mid)
                break
        refrig = rng.choice(list(REFRIGERANTS))
        hps_opts, lps_opts = REFRIGERANTS[refrig]
        hps = rng.choice(hps_opts)
        codes = rng.sample(FAULT_POOL, 14)
        code_prefix = rng.choice(["E", "F", "A"])
        code_nums = sorted(rng.sample(range(1, 60), 14))
        base_cfm = tons * 400
        models.append(Model(
            model_id=mid, manufacturer=mfr, prefix=prefix, tons=tons, refrigerant=refrig,
            voltage=rng.choice(["208-230/3/60", "460/3/60", "575/3/60"]),
            hps_cutout=hps, hps_reset=hps - rng.choice([110, 120, 140, 150]),
            lps_cutout=rng.choice(lps_opts),
            factory_charge_lb=round(tons * rng.uniform(1.6, 2.4), 1),
            min_ambient_f=rng.choice([0, 25, 35, 40, 45, 55]),
            crankcase_w=rng.choice([40, 60, 70, 90]),
            filter_size=rng.choice(["16x25x2", "20x25x2", "18x24x2", "20x20x2", "24x24x2"]),
            mocp_a=rng.choice([15, 20, 25, 30, 35, 40, 45, 50, 60]),
            discharge_coef=[round(rng.uniform(215, 260), 1), round(rng.uniform(4.2, 5.6), 2),
                            round(rng.uniform(0.012, 0.03), 4)],
            superheat_coef=[round(rng.uniform(10, 14), 1), round(rng.uniform(0.9, 1.3), 2),
                            round(rng.uniform(0.35, 0.55), 2)],
            fan_taps={str(t): [round(base_cfm * (0.7 + 0.12 * t) + rng.uniform(-60, 60)),
                               round(base_cfm * rng.uniform(0.35, 0.55))] for t in range(1, 6)},
            fault_codes={f"{code_prefix}{n:02d}": c for n, c in zip(code_nums, codes)},
            wire_colors=dict(zip(WIRED_COMPONENTS, rng.sample(WIRE_COLORS, len(WIRED_COMPONENTS)))),
        ))

    units: list[Unit] = []
    roof_locs = ["north roof", "south roof", "east parapet", "west curb", "penthouse", "main roof"]
    for n in range(1, n_units + 1):
        m = models[(n * 7) % len(models)] if n != 7 else models[0]
        units.append(Unit(
            unit_no=n, site=SITES[(n - 1) % len(SITES)], model_id=m.model_id,
            roof_location=rng.choice(roof_locs),
            serial=_serial(rng, m.prefix),
            mfg_date=f"{rng.randint(2014, 2024)}-{rng.randint(1, 12):02d}",
        ))
    # Unit 7 is the anchor scenario: R-410A unit tripping on high pressure.
    anchor = models[0]
    anchor.refrigerant = "R-410A"
    anchor.hps_cutout, anchor.hps_reset = 610, 470

    photos: list[Photo] = []
    start = date(2025, 4, 1)
    vague_notes = ["", "", "pic", "see pic", "before", "after", "replaced", "for office", "warranty",
                   "found this", "fyi", "img"]
    kinds = ["gauge"] * 30 + ["nameplate"] * 20 + ["failed_part"] * 50
    for i in range(n_photos):
        u = rng.choice(units)
        kind = rng.choice(kinds)
        if kind == "gauge":
            m = next(mm for mm in models if mm.model_id == u.model_id)
            amb = rng.randint(70, 108)
            params = {"high_psig": int(round(m.discharge_psig(amb) + rng.uniform(-25, 40))),
                      "low_psig": rng.randint(108, 150), "ambient_f": amb}
        elif kind == "nameplate":
            params = {}
        else:
            params = {"part": rng.choice(list(FAILED_PARTS))}
        photos.append(Photo(
            photo_id=f"IMG_{i:05d}",
            unit_no=u.unit_no, kind=kind,
            taken_at=(start + timedelta(days=rng.randint(0, 540))).isoformat(),
            uploaded_by=rng.choice(TECHS), note=rng.choice(vague_notes), params=params,
        ))
    # Anchor photos for unit 7: fouled condenser coil + gauge reading near cutout.
    photos.append(Photo("IMG_U7COIL", 7, "failed_part", "2026-07-18", "J. Alvarez", "unit 7 again",
                        {"part": "dirty_coil"}))
    photos.append(Photo("IMG_U7GAUGE", 7, "gauge", "2026-07-18", "J. Alvarez", "unit 7 readings",
                        {"high_psig": 585, "low_psig": 148, "ambient_f": 95}))

    calls = _build_calls(rng, models, units, n_calls)
    return World(seed=seed, models=models, units=units, photos=photos, calls=calls)


# --------------------------------------------------------------------------- calls

_GREET = [
    ("support", "Thanks for calling {mfr} technical support, this is Dana. Can I get the model and serial?"),
    ("support", "{mfr} tech line, this is Marcus speaking. What model are you working on today?"),
    ("support", "Technical support, this is Priya. Go ahead with the model number."),
]
_SMALLTALK = [
    ("tech", "Yeah, hang on, I'm up on the roof, it's windy up here."),
    ("support", "No problem, take your time."),
    ("tech", "Okay. Sorry about that. I had to get out of the wind."),
    ("support", "Sure. And who am I speaking with, and what company?"),
    ("tech", "This is with Summit Mechanical, the service contractor for the building."),
]


def _spell(model_id: str) -> str:
    return " ".join("dash" if ch == "-" else ch for ch in model_id)


def _build_calls(rng: random.Random, models: list[Model], units: list[Unit], n_calls: int) -> list[Call]:
    calls: list[Call] = []
    topics = ["bulletin", "firmware", "part", "charge_adjust"]
    start = date(2025, 5, 1)
    for i in range(n_calls):
        if i == 0:
            m, unit = models[0], next(u for u in units if u.unit_no == 7)
            topic = "anchor"
        else:
            unit = rng.choice(units)
            m = next(mm for mm in models if mm.model_id == unit.model_id) if rng.random() < 0.6 else rng.choice(models)
            unit = unit if unit.model_id == m.model_id else None
            topic = topics[i % len(topics)]
        tech = rng.choice(TECHS)
        turns: list[tuple[str, str]] = []
        g = rng.choice(_GREET)
        turns.append((g[0], g[1].format(mfr=m.manufacturer)))
        turns.append(("tech", f"Model is {m.model_id}. That's {_spell(m.model_id)}."))
        turns += rng.sample(_SMALLTALK, 2)
        facts: dict = {}
        if topic == "anchor":
            bulletin = "TB-2291"
            facts = {"bulletin": bulletin, "fix": "condenser fan motor run capacitor upsized to 7.5 microfarad",
                     "symptom": "high pressure trips above 90 F ambient"}
            turns += [
                ("tech", "I've got a unit that keeps tripping on high pressure. Mostly in the afternoon when it's hot."),
                ("support", "Okay. Is it the auto reset trip or is it going into the hard lockout?"),
                ("tech", "Both. It trips a few times and then it locks out. I reset it and it runs for an hour."),
                ("support", f"On that model there's a known issue. Technical bulletin T B twenty two ninety one. "
                            f"The condenser fan motor run capacitor was undersized from the factory. "
                            f"The fan slows down above about ninety degrees outdoor and head pressure climbs."),
                ("tech", "So what's the fix?"),
                ("support", "Replace the condenser fan capacitor with a seven point five microfarad capacitor. "
                            "The bulletin is twenty two ninety one. And clean the condenser coil while you're up there, "
                            "a fouled coil makes it a lot worse."),
                ("tech", "Seven point five microfarad. Got it. Bulletin twenty two ninety one."),
            ]
        elif topic == "bulletin":
            num = rng.randint(1100, 3999)
            facts = {"bulletin": f"TB-{num}", "symptom": "nuisance low pressure trips in cold weather",
                     "fix": f"add {rng.choice([90, 120, 180])} second low pressure bypass delay"}
            delay = facts["fix"].split()[1]
            turns += [
                ("tech", "I'm getting low pressure trips first thing in the morning when it's cold out."),
                ("support", f"That's covered by technical bulletin T B {num // 100} {num % 100:02d}. "
                            f"You need to set the low pressure bypass delay to {delay} seconds on startup."),
                ("tech", f"{delay} second bypass. And that bulletin number again?"),
                ("support", f"T B {num // 100} {num % 100:02d}."),
            ]
        elif topic == "firmware":
            ver = f"{rng.randint(2, 6)}.{rng.randint(0, 9)}.{rng.randint(1, 9)}"
            facts = {"firmware": ver, "symptom": "condenser fan motor feedback fault"}
            a, b, c = ver.split(".")
            turns += [
                ("tech", "The board keeps throwing a condenser fan feedback fault but the motor is running fine."),
                ("support", f"That's a known board issue. Update the control board firmware to version {a} point {b} point {c}. "
                            f"Anything below that will throw false fan feedback faults."),
                ("tech", f"Version {a} point {b} point {c}. Okay."),
            ]
        elif topic == "part":
            pn = f"{m.prefix}{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
            facts = {"part_number": pn, "part": "replacement control board"}
            p1, p2 = pn.split("-")
            turns += [
                ("tech", "The control board is dead. No status light at all, I've got twenty four volts in."),
                ("support", f"The original board is obsolete. The replacement part number is {' '.join(p1)} dash {' '.join(p2)}."),
                ("tech", "Can you repeat that part number?"),
                ("support", f"{' '.join(p1)} dash {' '.join(p2)}."),
            ]
        else:  # charge_adjust
            oz = rng.choice([4, 6, 8, 10, 12])
            facts = {"charge_adjust_oz": oz, "reason": "factory overcharge on early production"}
            turns += [
                ("tech", "Subcooling is reading high on this one, around eighteen degrees."),
                ("support", f"Early production units on that model were overcharged. Recover {oz} ounces from the factory charge "
                            f"and then verify with the charging chart."),
                ("tech", f"Pull {oz} ounces. Okay, thanks."),
            ]
        turns.append(("support", "Anything else I can help you with today?"))
        turns.append(("tech", "No, that's it. Thanks."))
        calls.append(Call(
            call_id=f"CALL_{i + 1:03d}",
            date=(start + timedelta(days=rng.randint(0, 520))).isoformat() if i else "2026-07-17",
            tech=tech, model_id=m.model_id, unit_no=unit.unit_no if unit else None,
            turns=turns, facts={"topic": topic, **facts},
        ))
    return calls
