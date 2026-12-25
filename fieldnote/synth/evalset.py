"""Build the 40-question eval set from ground truth.

15 text  -> answer is printed prose in a manual
10 audio -> answer was only ever spoken on a support call
15 visual -> answer exists only in pixels (chart curve, scanned table, wiring
             diagram, gauge needle, nameplate, failed-part photo). These are the
             'unanswerable from text alone' questions in the ship gate.

Each question carries a gold answer + grading rule + gold evidence locator so we
can score retrieval (did the right page/photo/call come back?) separately from
answer accuracy.
"""
from __future__ import annotations

import random
from collections import Counter

from .world import COMPONENT_NAMES, FAILED_PARTS, World

WIRE_WORDS = {"BLK": "black", "BLU": "blue", "BRN": "brown", "GRY": "gray", "ORN": "orange",
              "PNK": "pink", "RED": "red", "VIO": "violet", "WHT": "white", "YEL": "yellow"}
PART_KEYWORDS = {"capacitor": ["capacitor"], "contactor": ["contactor"], "fan_blade": ["blade"],
                 "iced_coil": ["ice", "iced", "frost", "frozen"], "dirty_coil": ["dirty", "debris", "foul", "clog"],
                 "oil_stain": ["oil", "leak"]}


def _q(qid, modality, question, grade, evidence, needs="text"):
    return {"id": qid, "category": modality, "requires": needs, "question": question,
            "grade": grade, "gold_evidence": evidence}


def build_eval(w: World, seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    qs: list[dict] = []
    units_by_model = {}
    for u in w.units:
        units_by_model.setdefault(u.model_id, []).append(u)
    models = [m for m in w.models if m.model_id in units_by_model]  # models in the fleet
    others = [m for m in w.models if m.model_id not in units_by_model]
    rng.shuffle(models)

    def ref(m, use_unit: bool):
        """Refer to equipment the way a tech would: by fleet unit number or by model."""
        if use_unit and m.model_id in units_by_model:
            u = units_by_model[m.model_id][0]
            return f"unit {u.unit_no}"
        return f"the {m.model_id}"

    def man(m, page_key=None, page=None):
        return {"modality": "pdf", "doc": f"{m.model_id}.pdf", "page": page if page else m.pages.get(page_key)}

    # ------------------------------------------------------------------ text (15)
    text_templates = [
        ("At what pressure does the high pressure switch open on {r}?", "high pressure switch (HPS)", lambda m: {"type": "number", "value": m.hps_cutout, "tol": 0}),
        ("What pressure does the HPS reset (close) at on {r}?", "high pressure switch (HPS)", lambda m: {"type": "number", "value": m.hps_reset, "tol": 0}),
        ("What's the low pressure switch cutout on {r}?", "low pressure switch (LPS)", lambda m: {"type": "number", "value": m.lps_cutout, "tol": 0}),
        ("How much refrigerant does {r} ship with from the factory, per circuit?", "factory refrigerant charge", lambda m: {"type": "number", "value": m.factory_charge_lb, "tol": 0.05}),
        ("What's the lowest outdoor temperature {r} can run mechanical cooling without a low ambient kit?", "permitted down to", lambda m: {"type": "number", "value": m.min_ambient_f, "tol": 0}),
        ("How many watts is the crankcase heater on {r}?", "crankcase heater on", lambda m: {"type": "number", "value": m.crankcase_w, "tol": 0}),
        ("What size return air filters does {r} take?", "Return air filters for", lambda m: {"type": "string", "value": m.filter_size}),
        ("What's the max overcurrent protection (MOCP) for {r}?", "maximum overcurrent", lambda m: {"type": "number", "value": m.mocp_a, "tol": 0}),
    ]
    pool = models + others
    for i in range(15):
        m = pool[i % len(pool)]
        tmpl, phrase, grader = text_templates[i % len(text_templates)]
        ev = {**man(m), "find": phrase}  # page resolved after rendering by searching the PDF text
        qs.append(_q(f"T{i + 1:02d}", "text", tmpl.format(r=ref(m, i % 3 == 0)), grader(m), [ev]))

    # ------------------------------------------------------------------ audio (10)
    seen = Counter((c.model_id, c.facts["topic"]) for c in w.calls)
    calls = [c for c in w.calls if c.facts["topic"] != "anchor" and seen[(c.model_id, c.facts["topic"])] == 1]
    rng.shuffle(calls)
    for i, c in enumerate(calls[:10]):
        m = w.model(c.model_id)
        t = c.facts["topic"]
        if t == "bulletin":
            q = f"Support gave us a tech bulletin for cold-morning low pressure trips on the {m.model_id}. What's the bulletin number?"
            g = {"type": "string", "value": c.facts["bulletin"]}
        elif t == "firmware":
            q = f"What control board firmware version did the manufacturer say fixes false condenser fan feedback faults on the {m.model_id}?"
            g = {"type": "string", "value": c.facts["firmware"]}
        elif t == "part":
            q = f"What's the part number for the replacement control board on the {m.model_id}? Support gave it to us on a call."
            g = {"type": "string", "value": c.facts["part_number"]}
        else:
            q = f"How many ounces of refrigerant did support tell us to recover from early production {m.model_id} units?"
            g = {"type": "number", "value": c.facts["charge_adjust_oz"], "tol": 0}
        qs.append(_q(f"A{i + 1:02d}", "audio", q, g, [{"modality": "audio", "call": c.call_id}]))

    # ------------------------------------------------------------------ visual (15)
    vis: list[dict] = []
    fleet = list(models)
    rng.shuffle(fleet)
    # discharge chart x3 -- off-grid ambient so a caption can't carry it
    for m in fleet[:3]:
        amb = rng.choice([83, 87, 92, 97, 102, 106])
        ra = rng.choice([70, 75, 80])
        vis.append(("discharge", m, f"{ref(m, True).capitalize()} is running at {amb} F outdoor with {ra} F return air. "
                    f"Per the manual's normal operating chart, what discharge pressure should it be at?",
                    {"type": "number", "value": round(m.discharge_psig(amb, ra)), "tol": 12}, man(m, "discharge_chart")))
    for m in fleet[3:6]:
        wb, db = rng.choice([57, 59, 61, 63, 65, 67]), rng.choice([85, 95, 105])
        vis.append(("superheat", m, f"Charging {ref(m, rng.random() < 0.5)}: indoor wet bulb is {wb} F and outdoor is {db} F. "
                    f"What target superheat does the charging chart give?",
                    {"type": "number", "value": round(m.target_superheat(wb, db), 1), "tol": 1.5}, man(m, "superheat_chart")))
    for m in fleet[6:8]:
        tap, esp = rng.choice(list(m.fan_taps)), rng.choice([0.35, 0.45, 0.55, 0.65, 0.75])
        vis.append(("fan", m, f"On {ref(m, False)}, blower speed tap {tap} at {esp} in. w.c. external static -- how many CFM?",
                    {"type": "number", "value": round(m.fan_cfm(tap, esp)), "tol": 60}, man(m, "fan_chart")))
    for m in fleet[8:10]:
        code, meaning = rng.choice(sorted(m.fault_codes.items()))
        vis.append(("fault", m, f"The board on {ref(m, True)} is flashing {code}. What does that code mean?",
                    {"type": "text", "value": meaning}, man(m, "fault_table")))
    m = fleet[10]
    comp = rng.choice(list(m.wire_colors))
    vis.append(("wiring", m, f"What wire color are the {COMPONENT_NAMES[comp]} leads on the {m.model_id} wiring diagram?",
                {"type": "choice", "value": m.wire_colors[comp], "accept": [m.wire_colors[comp], WIRE_WORDS[m.wire_colors[comp]]]},
                man(m, "wiring_diagram")))

    photos = [p for p in w.photos if not p.photo_id.startswith("IMG_U7")]
    def unique_photo(kind, extra=lambda p: True):
        cands = [p for p in photos if p.kind == kind and extra(p)]
        rng.shuffle(cands)
        for p in cands:
            same = [q for q in photos if q.unit_no == p.unit_no and q.taken_at == p.taken_at]
            if len(same) == 1:
                return p
        raise RuntimeError(f"no unique {kind} photo")
    p = unique_photo("gauge")
    vis.append(("gauge", None, f"What was the high side (discharge) pressure on the gauge photo from unit {p.unit_no} taken {p.taken_at}?",
                {"type": "number", "value": p.params["high_psig"], "tol": 15}, {"modality": "photo", "photo": p.photo_id}))
    p = unique_photo("nameplate", lambda p: sum(1 for q in photos if q.unit_no == p.unit_no and q.kind == "nameplate") >= 1)
    vis.append(("nameplate", None, f"What's the serial number of unit {p.unit_no}?",
                {"type": "string", "value": w.unit(p.unit_no).serial},
                {"modality": "photo", "photo": p.photo_id, "any_of_kind": "nameplate", "unit": p.unit_no}))
    p = unique_photo("failed_part", lambda p: p.params["part"] in ("capacitor", "contactor"))
    vis.append(("failed_part", None, f"What component had failed in the photo uploaded for unit {p.unit_no} on {p.taken_at}?",
                {"type": "keywords", "any": PART_KEYWORDS[p.params["part"]], "value": FAILED_PARTS[p.params["part"]]},
                {"modality": "photo", "photo": p.photo_id}))
    anchor = w.model(w.unit(7).model_id)
    vis.append(("anchor", anchor, "Unit 7 keeps tripping on high pressure. What head pressure did J. Alvarez measure on it on "
                "2026-07-18, how does that compare to the HPS cutout, and what's likely causing it?",
                {"type": "number+keywords", "value": 585, "tol": 15, "any": ["coil", "capacitor", "2291"]},
                {"modality": "photo", "photo": "IMG_U7GAUGE"}))
    for i, (kind, _m, q, g, ev) in enumerate(vis):
        qs.append(_q(f"V{i + 1:02d}", "visual", q, g, [ev], needs="pixels"))
        qs[-1]["visual_kind"] = kind
    assert len(qs) == 40, len(qs)
    return qs

