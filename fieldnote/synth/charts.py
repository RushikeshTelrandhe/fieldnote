"""Matplotlib renderers for manual figures. The numbers a tech needs live only in
these pixels (curves, grid, table cells, wire labels) -- never in the PDF text layer."""
from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from .world import COMPONENT_NAMES, Model  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def _finish(fig, out: Path, scan: bool = False, seed: int = 0) -> Path:
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if scan:  # make scanned-table pages look scanned: slight rotation, blur, toner noise
        rng = np.random.default_rng(seed)
        im = Image.open(out).convert("L")
        im = im.rotate(float(rng.uniform(-0.8, 0.8)), expand=True, fillcolor=255)
        arr = np.asarray(im).astype(np.float32)
        arr = arr * 0.93 + 12 + rng.normal(0, 7, arr.shape)
        im = Image.fromarray(arr.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5))
        im.save(out)
    return out


def discharge_chart(m: Model, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    t = np.linspace(65, 115, 200)
    for ra, ls in [(70, ":"), (75, "-"), (80, "--")]:
        ax.plot(t, [m.discharge_psig(x, ra) for x in t], "k", ls=ls, lw=1.6, label=f"{ra} F return air")
    lo = int(min(m.discharge_psig(65, 70), 9999) // 50 * 50)
    hi = int(m.discharge_psig(115, 80) // 50 * 50 + 50)
    ax.set_ylim(lo, hi)
    ax.set_xlim(65, 115)
    ax.set_yticks(range(lo, hi + 1, 50))
    ax.set_yticks(range(lo, hi + 1, 10), minor=True)
    ax.set_xticks(range(65, 116, 5))
    ax.set_xticks(range(65, 116, 1), minor=True)
    ax.grid(which="major", color="0.55", lw=0.8)
    ax.grid(which="minor", color="0.85", lw=0.4)
    ax.set_xlabel("Outdoor ambient temperature (F)")
    ax.set_ylabel("Discharge (liquid line) pressure (psig)")
    ax.set_title(f"{m.model_id}  {m.refrigerant}  Normal operating discharge pressure", fontsize=10)
    ax.legend(loc="upper left", fontsize=9)
    return _finish(fig, out)


def superheat_chart(m: Model, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    wb = np.linspace(50, 76, 100)
    for db, ls in zip([75, 85, 95, 105, 115], ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]):
        ax.plot(wb, [m.target_superheat(w, db) for w in wb], "k", ls=ls, lw=1.5)
        y_end = m.target_superheat(76, db)
        ax.annotate(f"{db} F OD", (76, y_end), xytext=(4, 0), textcoords="offset points", fontsize=8, va="center")
    ax.set_xlim(50, 76)
    ax.set_ylim(0, 44)
    ax.set_xticks(range(50, 77, 2))
    ax.set_xticks(range(50, 77, 1), minor=True)
    ax.set_yticks(range(0, 45, 4))
    ax.set_yticks(range(0, 45, 1), minor=True)
    ax.grid(which="major", color="0.55", lw=0.8)
    ax.grid(which="minor", color="0.88", lw=0.4)
    ax.set_xlabel("Indoor entering air wet bulb (F)")
    ax.set_ylabel("Target suction superheat (F)")
    ax.set_title(f"{m.model_id}  Superheat charging chart (fixed orifice)", fontsize=10)
    return _finish(fig, out)


def fan_chart(m: Model, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    esp = np.linspace(0.1, 1.0, 100)
    for tap in sorted(m.fan_taps):
        y = [m.fan_cfm(tap, e) for e in esp]
        ax.plot(esp, y, "k", lw=1.4)
        ax.annotate(f"Tap {tap}", (0.1, y[0]), xytext=(-34, 0), textcoords="offset points", fontsize=8, va="center")
    ys = [m.fan_cfm(t, e) for t in m.fan_taps for e in (0.1, 1.0)]
    lo, hi = int(min(ys) // 200 * 200), int(max(ys) // 200 * 200 + 200)
    ax.set_ylim(lo, hi)
    ax.set_xlim(0.0, 1.05)
    ax.set_yticks(range(lo, hi + 1, 200))
    ax.set_yticks(range(lo, hi + 1, 50), minor=True)
    ax.set_xticks(np.arange(0.1, 1.01, 0.1))
    ax.set_xticks(np.arange(0.1, 1.01, 0.05), minor=True)
    ax.grid(which="major", color="0.55", lw=0.8)
    ax.grid(which="minor", color="0.88", lw=0.4)
    ax.set_xlabel("External static pressure (in. w.c.)")
    ax.set_ylabel("Airflow (CFM)")
    ax.set_title(f"{m.model_id}  Indoor blower performance, dry coil", fontsize=10)
    return _finish(fig, out)


def fault_table(m: Model, out: Path, seed: int) -> Path:
    rows = [[code, meaning] for code, meaning in sorted(m.fault_codes.items())]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(rows) + 0.8))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=["Code", "Description"], loc="center",
                   cellLoc="left", colWidths=[0.14, 0.86])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.35)
    for (r, _c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.85")
    ax.set_title(f"{m.model_id} control board status codes", fontsize=10)
    return _finish(fig, out, scan=True, seed=seed)


def wiring_diagram(m: Model, out: Path, seed: int) -> Path:
    rng = random.Random(seed)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((40, 8), 22, 54, boxstyle="round,pad=0.4", fc="0.95", ec="k", lw=1.5))
    ax.text(51, 64, "UNIT CONTROL BOARD", ha="center", fontsize=9, weight="bold")
    comps = list(m.wire_colors.items())
    rng.shuffle(comps)
    for i, (comp, color) in enumerate(comps):
        left = i % 2 == 0
        y = 55 - (i // 2) * 16 - (6 if not left else 0)
        cx = 12 if left else 88
        ax.add_patch(FancyBboxPatch((cx - 9, y - 3.5), 18, 7, boxstyle="round,pad=0.3", fc="white", ec="k"))
        ax.text(cx, y + 0.7, comp, ha="center", fontsize=9, weight="bold")
        ax.text(cx, y - 2.0, COMPONENT_NAMES[comp].upper(), ha="center", fontsize=4.8)
        bx = 40 if left else 62
        for dy in (1.2, -1.2):
            x0, x1 = (cx + 9, bx) if left else (bx, cx - 9)
            ax.plot([x0, x1], [y + dy, y + dy], "k", lw=1.1)
        lx = (cx + 9 + bx) / 2 if left else (bx + cx - 9) / 2
        ax.text(lx, y + 2.3, color, ha="center", fontsize=8,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
        ax.text(bx + (1 if left else -1), y, f"{comp}1/{comp}2", ha="left" if left else "right", fontsize=6)
    ax.text(50, 2, "WIRE COLOR CODE: BLK BLACK  BLU BLUE  BRN BROWN  GRY GRAY  ORN ORANGE  "
                   "PNK PINK  RED RED  VIO VIOLET  WHT WHITE  YEL YELLOW", ha="center", fontsize=5.5)
    ax.set_title(f"{m.model_id} field wiring - safety and sensor circuits", fontsize=10)
    return _finish(fig, out)
