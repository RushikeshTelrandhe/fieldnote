"""Render one installation/service manual PDF per equipment model.

Real text layer for prose (so a text pipeline has a fair shot at text facts);
figures and the fault table are raster images (the way scanned/legacy manuals
arrive), with only a document-native label like "Figure 6-2 ..." in the text."""
from __future__ import annotations

import random
import tempfile
import textwrap
from pathlib import Path

import pymupdf as fitz

from . import charts
from .world import Model

W, H = 612, 792
MARGIN = 54
FONT = "helv"
BOLD = "hebo"

FILLER_SECTIONS = {
    "Installation clearances": [
        "Provide a minimum of {a} inches of clearance on the condenser coil side and {b} inches on the service access side. "
        "Overhead clearance must be unobstructed for condenser discharge air.",
        "Do not install the unit where exhaust from other equipment can be drawn into the outdoor coil. Recirculation of "
        "condenser air raises head pressure and reduces capacity.",
        "Roof curbs must be level within {c} inch per 10 feet. Use the factory roof curb or a curb adapter listed for this cabinet.",
    ],
    "Rigging and handling": [
        "Use spreader bars of at least {a} inches when lifting the unit to prevent damage to the top panel. "
        "Lift only from the base rail lifting holes.",
        "The shipping weight of the unit with packaging is approximately {d} pounds. Verify crane capacity before lifting.",
        "Remove the shipping brackets from the compressor mounts before start-up. Leaving brackets installed causes "
        "excessive vibration and noise.",
    ],
    "Ductwork": [
        "Supply and return duct connections must be sealed and insulated where they pass through unconditioned space.",
        "Size ductwork for a maximum external static pressure of {e} in. w.c. at rated airflow.",
        "A minimum straight run of {a} inches is recommended downstream of the supply opening before the first elbow.",
    ],
    "Condensate drain": [
        "Install a P-trap with a minimum depth of {b} inches. The drain pan operates under negative pressure.",
        "Pitch the condensate line at least 1/4 inch per foot away from the unit and prime the trap before start-up.",
    ],
    "Maintenance schedule": [
        "Inspect and replace return air filters every {f} months, or more frequently in dusty environments.",
        "Clean the outdoor coil at least annually. Use a low pressure water rinse from the inside out. Do not use high "
        "pressure washers, which fold fins and restrict airflow.",
        "Check belt tension and condition on belt drive blowers quarterly. Verify motor amperage against nameplate.",
        "Inspect electrical connections annually and tighten as required. Discolored terminals indicate overheating.",
    ],
    "Warranty": [
        "The compressor is warranted for {g} years from the date of installation when registered within 60 days.",
        "Warranty does not cover damage caused by improper installation, lack of maintenance, or operation outside "
        "published limits.",
        "Contact technical support with the model and serial number before replacing any warranted component.",
    ],
    "Economizer": [
        "The economizer changeover setpoint is field adjustable. Factory default is dry bulb changeover.",
        "Verify the outdoor air damper strokes fully open and closed during commissioning.",
        "Minimum position should be set per the ventilation requirements of the building, typically {h} percent.",
    ],
    "Start-up checklist": [
        "Verify the crankcase heater has been energized for at least {i} hours before starting the compressor.",
        "Confirm phase rotation. Scroll compressors running backwards are noisy and do not pump.",
        "Record suction pressure, discharge pressure, supply air and return air temperatures on the start-up sheet.",
    ],
}


class _Writer:
    def __init__(self, doc: fitz.Document, m: Model, rng: random.Random):
        self.doc, self.m, self.rng = doc, m, rng
        self.page: fitz.Page | None = None
        self.y = 0.0

    def new_page(self) -> fitz.Page:
        self.page = self.doc.new_page(width=W, height=H)
        n = self.doc.page_count
        self.page.insert_text((MARGIN, 36), f"{self.m.manufacturer}  |  {self.m.model_id} Installation, Operation and Service",
                              fontname=FONT, fontsize=7.5, color=(0.35, 0.35, 0.35))
        self.page.insert_text((W / 2 - 10, H - 30), f"{n}", fontname=FONT, fontsize=8)
        self.y = 64
        return self.page

    def _ensure(self, h: float):
        if self.page is None or self.y + h > H - 60:
            self.new_page()

    def heading(self, text: str, size: float = 13):
        self._ensure(size + 30)
        self.y += 6
        self.page.insert_text((MARGIN, self.y + size), text, fontname=BOLD, fontsize=size)
        self.y += size + 10

    def para(self, text: str, size: float = 9.5):
        lines = textwrap.wrap(text, width=int((W - 2 * MARGIN) / (size * 0.5)))
        lh = size * 1.35
        self._ensure(lh * len(lines) + 8)
        for ln in lines:
            self.page.insert_text((MARGIN, self.y + size), ln, fontname=FONT, fontsize=size)
            self.y += lh
        self.y += 7

    def image(self, path: Path, label: str, max_h: float = 430):
        from PIL import Image
        with Image.open(path) as im:
            iw, ih = im.size
        w = W - 2 * MARGIN
        h = min(max_h, w * ih / iw)
        w = h * iw / ih
        self._ensure(h + 40)
        x0 = (W - w) / 2
        self.page.insert_image(fitz.Rect(x0, self.y, x0 + w, self.y + h), filename=str(path))
        self.y += h + 6
        self.page.insert_text((MARGIN, self.y + 9), label, fontname=BOLD, fontsize=8.5)
        self.y += 22
        return self.doc.page_count


def _filler(w: _Writer, rng: random.Random, n_sections: int):
    for name in rng.choices(list(FILLER_SECTIONS), k=n_sections):
        w.heading(name, 11.5)
        for tmpl in FILLER_SECTIONS[name]:
            w.para(tmpl.format(a=rng.choice([12, 18, 24, 36, 48]), b=rng.choice([2, 3, 4]),
                               c=rng.choice(["1/8", "1/4"]), d=rng.randint(450, 3200),
                               e=rng.choice([0.5, 0.75, 1.0]), f=rng.choice([1, 2, 3]),
                               g=rng.choice([5, 7, 10]), h=rng.choice([10, 15, 20]),
                               i=rng.choice([12, 24])))


def render_manual(m: Model, out_dir: Path, seed: int) -> Path:
    rng = random.Random(seed)
    doc = fitz.open()
    w = _Writer(doc, m, rng)
    tmp = Path(tempfile.mkdtemp(prefix="fn_fig_"))

    # Cover
    p = w.new_page()
    p.insert_text((MARGIN, 220), m.manufacturer, fontname=BOLD, fontsize=22)
    p.insert_text((MARGIN, 260), f"Model {m.model_id}", fontname=BOLD, fontsize=28)
    p.insert_text((MARGIN, 295), f"{m.tons:g}-Ton Packaged Rooftop Unit  |  {m.refrigerant}", fontname=FONT, fontsize=14)
    p.insert_text((MARGIN, 320), "Installation, Operation and Service Manual", fontname=FONT, fontsize=14)
    w.new_page()
    w.heading("Safety")
    for s in ["Disconnect all power before servicing. More than one disconnect may be required.",
              "Only qualified service personnel should install or service this equipment.",
              f"This unit contains {m.refrigerant} refrigerant under pressure. Use equipment rated for {m.refrigerant}.",
              "Wear safety glasses and gloves when handling refrigerant or brazing."]:
        w.para(s)

    _filler(w, rng, rng.randint(3, 6))

    w.heading("General specifications")
    w.para(f"The {m.model_id} is a {m.tons:g}-ton packaged rooftop unit using {m.refrigerant} refrigerant. "
           f"The unit is shipped with a factory refrigerant charge of {m.factory_charge_lb} lb per circuit. "
           f"Electrical supply is {m.voltage}.")
    w.para(f"The maximum overcurrent protection (MOCP) for the {m.model_id} is {m.mocp_a} amps. Use time-delay fuses or "
           f"HACR-type circuit breakers.")
    w.para(f"Return air filters for the {m.model_id} are size {m.filter_size} inches. The crankcase heater on the "
           f"{m.model_id} is rated {m.crankcase_w} watts.")

    _filler(w, rng, rng.randint(4, 7))

    w.heading("Refrigerant system controls")
    w.para(f"The high pressure switch (HPS) on the {m.model_id} opens at {m.hps_cutout} psig and closes at "
           f"{m.hps_reset} psig. Three HPS trips within one hour place the control in lockout.")
    w.para(f"The low pressure switch (LPS) opens at {m.lps_cutout} psig. Mechanical cooling on the {m.model_id} is "
           f"permitted down to {m.min_ambient_f} F outdoor ambient without a low ambient kit.")
    w.para("Compare operating discharge pressure to the normal operating pressure chart. Discharge pressure well above "
           "the chart value indicates restricted condenser airflow, a fouled condenser coil, a failing condenser fan "
           "motor or capacitor, non-condensables, or overcharge.")

    fig = charts.discharge_chart(m, tmp / "discharge.png")
    m.pages["discharge_chart"] = w.image(fig, f"Figure 6-2  {m.model_id} normal operating discharge pressure vs. outdoor ambient")
    w.new_page()
    w.heading("Charging")
    w.para("Charge fixed-orifice circuits by superheat using the chart below. Measure indoor entering wet bulb at the "
           "return and outdoor dry bulb at the condenser inlet. Allow 15 minutes of stable operation before reading.")
    fig = charts.superheat_chart(m, tmp / "superheat.png")
    m.pages["superheat_chart"] = w.image(fig, f"Figure 7-1  {m.model_id} superheat charging chart")

    _filler(w, rng, rng.randint(3, 6))

    w.new_page()
    w.heading("Indoor airflow")
    w.para("Select the blower speed tap that delivers 350 to 450 CFM per ton at the measured external static pressure.")
    fig = charts.fan_chart(m, tmp / "fan.png")
    m.pages["fan_chart"] = w.image(fig, f"Figure 8-3  {m.model_id} blower performance by speed tap")

    w.new_page()
    w.heading("Wiring")
    w.para("Field wiring must comply with the NEC and local codes. Safety and sensor circuits are shown below. "
           "Refer to the unit wiring label for the complete diagram.")
    fig = charts.wiring_diagram(m, tmp / "wiring.png", seed)
    m.pages["wiring_diagram"] = w.image(fig, f"Figure 9-1  {m.model_id} safety and sensor circuit wiring")

    w.new_page()
    w.heading("Troubleshooting")
    w.para("The control board displays a status code on the two-digit display. Record the code before cycling power; "
           "the active fault clears on power reset. Codes are listed in the table below.")
    fig = charts.fault_table(m, tmp / "faults.png", seed)
    m.pages["fault_table"] = w.image(fig, f"Table 10-1  {m.model_id} status codes", max_h=520)

    w.heading("High pressure trips", 11.5)
    w.para("Verify condenser fan rotation and amperage. Inspect the condenser fan capacitor. Clean the condenser coil. "
           "Check for overcharge by measuring subcooling. Confirm the HPS setpoint with a calibrated gauge.")
    _filler(w, rng, rng.randint(3, 6))

    out = out_dir / f"{m.model_id}.pdf"
    doc.set_metadata({"title": f"{m.model_id} Installation, Operation and Service Manual", "author": m.manufacturer})
    doc.save(out, deflate=True, garbage=3)
    doc.close()
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    return out
