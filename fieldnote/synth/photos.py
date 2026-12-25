"""Procedural 'job-site photos': gauge manifolds, nameplates, failed parts.

These stand in for phone photos uploaded from roofs: off-angle, noisy, JPEG'd.
The fact a question needs (needle position, serial number, what the part is)
exists only in the pixels; the tech's note in the field app is usually useless."""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .world import Model, Photo, Unit

SIZE = (1024, 768)


def _font(size: int, mono: bool = False, bold: bool = False):
    names = (["consolab.ttf", "consola.ttf"] if mono else []) + (["arialbd.ttf"] if bold else []) + ["arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        for base in ("C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/", ""):
            try:
                return ImageFont.truetype(base + n, size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def _background(rng: random.Random, kind: str) -> Image.Image:
    a = np.random.default_rng(rng.randint(0, 2**31))
    w, h = SIZE
    if kind == "gravel":
        base = a.integers(90, 150, (h // 4, w // 4, 1)).repeat(3, 2).astype(np.float32)
        base *= np.array([1.0, 0.97, 0.9])
        img = Image.fromarray(base.clip(0, 255).astype(np.uint8)).resize(SIZE, Image.NEAREST)
    else:  # sheet metal cabinet
        g = np.linspace(150, 200, w)[None, :, None].repeat(h, 0).repeat(3, 2)
        g += a.normal(0, 4, g.shape)
        img = Image.fromarray(g.clip(0, 255).astype(np.uint8))
    return img


def _camera(img: Image.Image, rng: random.Random, out: Path):
    """Phone-camera degradation: tilt, perspective, blur, exposure, noise, vignette, JPEG."""
    img = img.rotate(rng.uniform(-9, 9), resample=Image.BICUBIC, fillcolor=(60, 60, 60))
    w, h = img.size
    d = rng.uniform(0, 0.06)
    coeffs = _persp([(0, 0), (w, 0), (w, h), (0, h)],
                    [(w * d * rng.random(), h * d * rng.random()), (w - w * d * rng.random(), 0),
                     (w, h - h * d * rng.random()), (w * d * rng.random(), h)])
    img = img.transform(img.size, Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=(60, 60, 60))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.1)))
    arr = np.asarray(img).astype(np.float32)
    arr = arr * rng.uniform(0.75, 1.15) + rng.uniform(-15, 15)
    yy, xx = np.mgrid[0:h, 0:w]
    vig = 1 - 0.35 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    arr *= vig[..., None]
    arr += np.random.default_rng(rng.randint(0, 2**31)).normal(0, 5, arr.shape)
    Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(out, quality=rng.randint(62, 82))


def _persp(src, dst):
    m = []
    for (x, y), (u, v) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        m.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.array(m, dtype=float)
    b = np.array(src, dtype=float).reshape(8)
    return np.linalg.solve(a, b).tolist()


# ----------------------------------------------------------------------- gauges

def _dial(d: ImageDraw.ImageDraw, cx, cy, r, vmin, vmax, value, major, minor, color, label, inner_label):
    d.ellipse([cx - r - 14, cy - r - 14, cx + r + 14, cy + r + 14], fill=color)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(245, 245, 240), outline=(20, 20, 20), width=3)
    a0, a1 = 225, -45  # degrees, clockwise sweep of 270
    def ang(v):
        return math.radians(a0 - (v - vmin) / (vmax - vmin) * (a0 - a1))
    v = vmin
    while v <= vmax + 1e-6:
        t = ang(v)
        is_major = abs((v - vmin) % major) < 1e-6
        r0 = r - (22 if is_major else 11)
        d.line([cx + r0 * math.cos(t), cy - r0 * math.sin(t), cx + (r - 3) * math.cos(t), cy - (r - 3) * math.sin(t)],
               fill=(10, 10, 10), width=3 if is_major else 1)
        if is_major:
            f = _font(int(r * 0.12), bold=True)
            tx, ty = cx + (r - 44) * math.cos(t), cy - (r - 44) * math.sin(t)
            d.text((tx, ty), f"{int(v)}", font=f, fill=(10, 10, 10), anchor="mm")
        v += minor
    d.text((cx, cy + r * 0.38), inner_label, font=_font(int(r * 0.11), bold=True), fill=(10, 10, 10), anchor="mm")
    d.text((cx, cy + r * 0.55), "PSIG", font=_font(int(r * 0.09)), fill=(40, 40, 40), anchor="mm")
    t = ang(value)
    d.line([cx - 18 * math.cos(t), cy + 18 * math.sin(t), cx + (r - 18) * math.cos(t), cy - (r - 18) * math.sin(t)],
           fill=(180, 20, 20) if label == "HIGH" else (20, 20, 20), width=5)
    d.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(30, 30, 30))
    d.text((cx, cy - r - 40), label, font=_font(30, bold=True), fill=(240, 240, 240), anchor="mm")


def gauge_photo(p: Photo, m: Model, rng: random.Random, out: Path):
    img = _background(rng, "metal")
    d = ImageDraw.Draw(img)
    d.rectangle([90, 520, 930, 640], fill=(40, 40, 45))  # manifold body
    for x, c in [(250, (30, 60, 170)), (510, (200, 200, 60)), (770, (170, 30, 30))]:
        d.rectangle([x - 18, 640, x + 18, 768], fill=c)  # hoses
    _dial(d, 300, 330, 190, 0, 350, p.params["low_psig"], 50, 10, (30, 60, 170), "LOW", m.refrigerant)
    _dial(d, 724, 330, 190, 0, 800, p.params["high_psig"], 100, 20, (170, 30, 30), "HIGH", m.refrigerant)
    _camera(img, rng, out)


# --------------------------------------------------------------------- nameplate

def nameplate_photo(p: Photo, u: Unit, m: Model, rng: random.Random, out: Path):
    img = _background(rng, "metal")
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 140, 110, 884, 660
    d.rounded_rectangle([x0, y0, x1, y1], 12, fill=(210, 212, 205), outline=(90, 90, 90), width=4)
    for sx, sy in [(x0 + 22, y0 + 22), (x1 - 22, y0 + 22), (x0 + 22, y1 - 22), (x1 - 22, y1 - 22)]:
        d.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], fill=(120, 120, 120))
    d.text(((x0 + x1) / 2, y0 + 50), m.manufacturer.upper(), font=_font(34, bold=True), fill=(20, 20, 20), anchor="mm")
    rows = [("MODEL NO.", m.model_id), ("SERIAL NO.", u.serial), ("MFG DATE", u.mfg_date),
            ("VOLTS/PH/HZ", m.voltage), ("MOCP", f"{m.mocp_a} A"),
            ("REFRIGERANT", f"{m.refrigerant}   {m.factory_charge_lb} LB"),
            ("DESIGN PRESS.", f"HI {m.hps_cutout + 40}  LO 300 PSIG")]
    y = y0 + 110
    for k, v in rows:
        d.text((x0 + 50, y), k, font=_font(24), fill=(40, 40, 40))
        d.text((x0 + 300, y), v, font=_font(30, mono=True), fill=(10, 10, 10))
        d.line([x0 + 40, y + 46, x1 - 40, y + 46], fill=(150, 150, 150), width=1)
        y += 66
    # grime
    a = np.asarray(img).astype(np.float32)
    g = np.random.default_rng(rng.randint(0, 2**31))
    for _ in range(rng.randint(2, 6)):
        cx, cy, rr = g.integers(x0, x1), g.integers(y0, y1), g.integers(30, 110)
        yy, xx = np.ogrid[: a.shape[0], : a.shape[1]]
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < rr * rr
        a[mask] *= g.uniform(0.75, 0.92)
    _camera(Image.fromarray(a.clip(0, 255).astype(np.uint8)), rng, out)


# ------------------------------------------------------------------ failed parts

def _fins(d, box, rng, color=(160, 165, 170)):
    x0, y0, x1, y1 = box
    for x in range(x0, x1, 5):
        d.line([x, y0, x, y1], fill=tuple(max(0, c - rng.randint(0, 30)) for c in color), width=2)
    for y in range(y0 + 20, y1, 48):
        d.line([x0, y, x1, y], fill=(184, 115, 51), width=7)  # copper tubes


def part_photo(p: Photo, rng: random.Random, out: Path):
    part = p.params["part"]
    if part in ("iced_coil", "dirty_coil"):
        img = Image.new("RGB", SIZE, (90, 90, 95))
        d = ImageDraw.Draw(img)
        _fins(d, (0, 0, SIZE[0], SIZE[1]), rng)
        a = np.asarray(img).astype(np.float32)
        g = np.random.default_rng(rng.randint(0, 2**31))
        noise = np.asarray(Image.fromarray(g.integers(0, 255, (48, 64), dtype=np.uint8)).resize(SIZE, Image.BICUBIC)) / 255
        if part == "iced_coil":
            frost = (noise > 0.35)[..., None]
            a = np.where(frost, a * 0.25 + np.array([235, 240, 248]) * 0.75, a)
        else:
            dirt = (noise > 0.3)[..., None]
            fuzz = np.array([120, 105, 80]) + g.normal(0, 18, a.shape)
            a = np.where(dirt, a * 0.2 + fuzz * 0.8, a)
        img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    elif part == "capacitor":
        img = _background(rng, "gravel")
        d = ImageDraw.Draw(img)
        cx, top, bot, r = 512, 200, 650, 150
        d.rectangle([cx - r, top, cx + r, bot], fill=(185, 188, 192))
        d.ellipse([cx - r, bot - 40, cx + r, bot + 40], fill=(165, 168, 172))
        d.ellipse([cx - r, top - 90, cx + r, top + 50], fill=(200, 202, 205), outline=(120, 120, 120), width=3)  # bulged top
        for tx in (cx - 70, cx, cx + 70):
            d.rectangle([tx - 14, top - 60, tx + 14, top - 25], fill=(210, 190, 120))
        d.text((cx - 60, top - 95), "HERM   C   FAN", font=_font(20, bold=True), fill=(30, 30, 30))
        d.rectangle([cx - r + 20, top + 120, cx + r - 20, top + 300], fill=(240, 240, 235))
        uf = rng.choice(["45+5", "35+5", "40+5", "55+5"])
        d.text((cx, top + 165), f"{uf} MFD", font=_font(44, bold=True), fill=(20, 20, 20), anchor="mm")
        d.text((cx, top + 220), "±6%  440 VAC  50/60Hz", font=_font(24), fill=(20, 20, 20), anchor="mm")
        d.text((cx, top + 260), "DUAL RUN CAPACITOR", font=_font(22, bold=True), fill=(20, 20, 20), anchor="mm")
        for _ in range(3):  # oil leak streaks
            x = rng.randint(cx - r + 10, cx + r - 10)
            d.line([x, top - 20, x + rng.randint(-10, 10), top + rng.randint(120, 300)], fill=(95, 80, 40), width=rng.randint(6, 14))
    elif part == "contactor":
        img = _background(rng, "metal")
        d = ImageDraw.Draw(img)
        d.rectangle([300, 150, 724, 640], fill=(40, 40, 42))
        d.rectangle([340, 260, 684, 520], fill=(225, 225, 220))
        for x in (400, 512, 624):
            for y in (200, 590):
                d.rectangle([x - 34, y - 26, x + 34, y + 26], fill=(190, 160, 80))
                d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=(140, 140, 140))
        d.text((512, 330), "DEFINITE PURPOSE", font=_font(26, bold=True), fill=(20, 20, 20), anchor="mm")
        d.text((512, 380), "CONTACTOR  3P  40A", font=_font(30, bold=True), fill=(20, 20, 20), anchor="mm")
        d.text((512, 430), "COIL 24 VAC", font=_font(24), fill=(20, 20, 20), anchor="mm")
        a = np.asarray(img).astype(np.float32)
        yy, xx = np.ogrid[: SIZE[1], : SIZE[0]]
        for cx, cy in [(400, 200), (512, 200), (512, 590)]:
            m = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 55 ** 2)))[..., None]
            a = a * (1 - 0.9 * m)  # scorch
        img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    elif part == "fan_blade":
        img = _background(rng, "gravel")
        d = ImageDraw.Draw(img)
        cx, cy = 512, 384
        d.ellipse([cx - 330, cy - 330, cx + 330, cy + 330], outline=(30, 30, 30), width=10)  # orifice ring
        broken = rng.randrange(3)
        for k in range(3):
            t = math.radians(k * 120 + rng.uniform(0, 30))
            reach = 140 if k == broken else 300
            pts = [(cx + 40 * math.cos(t + 1.2), cy + 40 * math.sin(t + 1.2)),
                   (cx + reach * math.cos(t + 0.35), cy + reach * math.sin(t + 0.35)),
                   (cx + reach * math.cos(t - 0.15), cy + reach * math.sin(t - 0.15)),
                   (cx + 40 * math.cos(t - 0.6), cy + 40 * math.sin(t - 0.6))]
            d.polygon(pts, fill=(70, 72, 75), outline=(20, 20, 20))
            if k == broken:  # jagged fracture
                ex, ey = pts[1:3]
                jag = [ex] + [((ex[0] + ey[0]) / 2 + rng.uniform(-18, 18), (ex[1] + ey[1]) / 2 + rng.uniform(-18, 18))] + [ey]
                d.line(jag, fill=(200, 200, 200), width=4)
        d.ellipse([cx - 45, cy - 45, cx + 45, cy + 45], fill=(25, 25, 25))
    else:  # oil_stain
        img = _background(rng, "metal")
        d = ImageDraw.Draw(img)
        d.rectangle([0, 340, 1024, 410], fill=(184, 115, 51))      # horizontal copper line
        d.rectangle([480, 0, 550, 380], fill=(184, 115, 51))       # tee
        d.ellipse([455, 325, 575, 425], fill=(200, 170, 90))       # braze joint
        a = np.asarray(img).astype(np.float32)
        yy, xx = np.ogrid[: SIZE[1], : SIZE[0]]
        m = np.exp(-(((xx - 515) ** 2) / (2 * 120 ** 2) + ((yy - 470) ** 2) / (2 * 160 ** 2)))[..., None]
        a = a * (1 - 0.75 * m) + np.array([40, 30, 5]) * m
        img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        d = ImageDraw.Draw(img)
        d.text((620, 560), "UV DYE", font=_font(22), fill=(180, 230, 60))
    _camera(img, rng, out)


def render_photo(p: Photo, u: Unit, m: Model, out_dir: Path, seed: int) -> Path:
    rng = random.Random(seed)
    out = out_dir / f"{p.photo_id}.jpg"
    if p.kind == "gauge":
        gauge_photo(p, m, rng, out)
    elif p.kind == "nameplate":
        nameplate_photo(p, u, m, rng, out)
    else:
        part_photo(p, rng, out)
    return out
