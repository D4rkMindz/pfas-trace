"""Static SVG excerpts of the map for the story page, built once per snapshot (never per request).

Each chapter id (c1..c8) maps to one SVG document. Geometry is plain equirectangular, x shrunk by cos(46.5°) so
France keeps its shape. Context: département outlines, Natural Earth rivers and a few big cities; rivers and
cities are optional (skipped when their file is missing).
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from pfas_trace.api.snapshot import WATER_UNIT, Snapshot
from pfas_trace.api.story import KEYS, REACH, levels

LEVEL = {1: "#2b8748", 2: "#836400", 3: "#993e00", 4: "#901e1c"}
LAND, NO_DATA, LINE, RIVER, INK, INK_DIM = "#e8edf0", "#c8ced4", "#ffffff", "#7fa6c6", "#2c3a48", "#5b6876"
FONT = "font-family:'Helvetica Neue',Arial,sans-serif"
FRANCE = (-5.2, 41.3, 9.6, 51.1)  # lon_min, lat_min, lon_max, lat_max of mainland France
K = math.cos(math.radians(46.5))
KM_PER_DEG = 111.2
CELL_KM = 10.0
CITIES = ("Paris", "Lyon", "Marseille", "Toulouse", "Bordeaux", "Lille", "Nantes", "Strasbourg")

# Every visible label of the figures, per language ("lang" query parameter). City names are not translated.
TEXT = {
    "en": {
        "levels": ("Below detection", "Detected", "Elevated", "High"), "no_samples": "No samples",
        "faded_none": "Faded: no PFAS detected", "faded_model": "Faded: model within ×{f}",
        "site": "Production site", "known": "Known PFAS user", "likely": "Likely PFAS user",
        "t1": "Départements of mainland France, coloured by their highest PFAS level",
        "t2": "Places tested, in 10 km cells by highest level; cells with no PFAS detected are faded",
        "t3": "Places tested for surface water, groundwater and drinking water",
        "surface": "Surface water", "ground": "Groundwater", "drinking": "Drinking water",
        "t4": "PFAS production sites, known users and likely users in mainland France",
        "bands": ("Up to 5 km", "5 to 25 km", "25 to 50 km", "Beyond 50 km"),
        "c5a": "Samples with PFAS detected,", "c5b": "by distance to the nearest producer or known user",
        "t5": "Detection share by distance band, and the 5, 25 and 50 km rings around one production site",
        "t6": "Samples per year and the share of samples with PFAS detected", "t6_none": "No samples per year",
        "per_year": "Samples per year", "share": "Share with PFAS detected", "thousands": "\u202f",
        "t7": "Water samples within 15 km of {name} in {city}",
        "t8": "Cells where the model missed by more than its typical error are solid; the rest are faded",
        "decimal": ".",
    },
    "de": {
        "levels": ("Unter der Nachweisgrenze", "Nachgewiesen", "Erhöht", "Hoch"), "no_samples": "Keine Proben",
        "faded_none": "Blass: keine PFAS nachgewiesen", "faded_model": "Blass: Modell innerhalb ×{f}",
        "site": "Produktionsstandort", "known": "Bekannter PFAS-Anwender", "likely": "Wahrscheinlicher PFAS-Anwender",
        "t1": "Départements des französischen Festlands, gefärbt nach ihrer höchsten PFAS-Stufe",
        "t2": "Untersuchte Orte in 10-km-Zellen nach höchster Stufe; Zellen ohne Nachweis sind blass",
        "t3": "Untersuchte Orte für Oberflächenwasser, Grundwasser und Trinkwasser",
        "surface": "Oberflächenwasser", "ground": "Grundwasser", "drinking": "Trinkwasser",
        "t4": "PFAS-Produktionsstandorte, bekannte und wahrscheinliche Anwender auf dem französischen Festland",
        "bands": ("Bis 5 km", "5 bis 25 km", "25 bis 50 km", "Über 50 km"),
        "c5a": "Proben mit nachgewiesenen PFAS,", "c5b": "nach Distanz zum nächsten Produzenten oder bekannten Anwender",
        "t5": "Nachweisanteil nach Distanzband und die Ringe von 5, 25 und 50 km um einen Produktionsstandort",
        "t6": "Proben pro Jahr und Anteil der Proben mit nachgewiesenen PFAS", "t6_none": "Keine Proben pro Jahr",
        "per_year": "Proben pro Jahr", "share": "Anteil mit PFAS nachgewiesen", "thousands": "\u202f",
        "t7": "Wasserproben im Umkreis von 15 km um {name} in {city}",
        "t8": "Zellen, in denen das Modell um mehr als den typischen Fehler danebenlag, sind deckend, die übrigen blass",
        "decimal": ",",
    },
}
LANGS = tuple(TEXT)

Proj = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


class Frame:
    """A projection of a lon/lat box onto a w×h canvas, keeping the aspect ratio and centring the box."""

    def __init__(self, box: tuple[float, float, float, float], w: float, h: float, pad: float = 8):
        self.box, self.w, self.h = box, w, h
        dx, dy = (box[2] - box[0]) * K, box[3] - box[1]
        self.s = min((w - 2 * pad) / dx, (h - 2 * pad) / dy)  # canvas units per degree of latitude
        self.ox, self.oy = (w - dx * self.s) / 2, (h - dy * self.s) / 2

    def __call__(self, lon, lat):
        lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
        return self.ox + (lon - self.box[0]) * K * self.s, self.oy + (self.box[3] - lat) * self.s

    def km(self, km: float) -> float:
        return km / KM_PER_DEG * self.s


def _f(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def _line(coords, p: Frame, close: bool, step: float = 1.5) -> str:
    """Whole canvas units, points closer than `step` to the last kept one dropped, relative commands: small files."""
    c = np.asarray(coords, dtype=float)
    x, y = p(c[:, 0], c[:, 1])
    kept = [(round(x[0]), round(y[0]))]
    for i in range(1, len(x)):
        if (x[i] - kept[-1][0]) ** 2 + (y[i] - kept[-1][1]) ** 2 >= step * step or i == len(x) - 1:
            pt = (round(x[i]), round(y[i]))
            if pt != kept[-1]:
                kept.append(pt)
    if len(kept) < 2:
        return ""
    rel = " ".join(f"{b[0] - a[0]} {b[1] - a[1]}" for a, b in zip(kept, kept[1:]))
    return f"M{kept[0][0]} {kept[0][1]}l{rel}" + ("z" if close else "")


def _polygon_d(geom: dict, p: Frame) -> str:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return "".join(_line(ring, p, True) for poly in polys for ring in poly)


def _bbox(coords) -> tuple[float, float, float, float]:
    c = np.asarray([pt for part in _flat(coords) for pt in part], dtype=float)
    return c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()


def _flat(coords):
    """Lists of points, from any GeoJSON nesting depth."""
    if isinstance(coords[0][0], (int, float)):
        yield coords
    else:
        for c in coords:
            yield from _flat(c)


def _overlaps(b, box) -> bool:
    return b[0] <= box[2] and b[2] >= box[0] and b[1] <= box[3] and b[3] >= box[1]


def _svg(w: float, h: float, title: str, body: str) -> bytes:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_f(w)} {_f(h)}" role="img">'
            f"<title>{escape(title)}</title>{body}</svg>").encode()


def _text(x: float, y: float, s: str, size: float = 13, anchor: str = "start", weight: int = 400,
          fill: str = INK, halo: bool = False) -> str:
    ring = ' stroke="#fff" stroke-width="3" stroke-linejoin="round" paint-order="stroke"' if halo else ""
    return (f'<text x="{_f(x)}" y="{_f(y)}" font-size="{_f(size)}" font-weight="{weight}" text-anchor="{anchor}" '
            f'fill="{fill}"{ring} style="{FONT}">{escape(s)}</text>')


class Geo:
    """Context layers read once per figure build: départements (required), rivers and cities (optional)."""

    def __init__(self, geo_dir: Path | str):
        geo_dir = Path(geo_dir)
        self.departements = json.loads((geo_dir / "departements.geojson").read_text())["features"]
        rivers = geo_dir / "rivers.geojson"
        self.rivers = json.loads(rivers.read_text())["features"] if rivers.is_file() else []
        communes = geo_dir / "communes.json"
        rows = json.loads(communes.read_text()) if communes.is_file() else []
        first = {}
        for name, lon, lat, _ in rows:
            first.setdefault(name, (lon, lat))  # "Paris" etc. are unique among the big cities
        self.cities = [(n, *first[n]) for n in CITIES if n in first]
        self._dep_box = [_bbox(f["geometry"]["coordinates"]) for f in self.departements]
        self._riv_box = [_bbox(f["geometry"]["coordinates"]) for f in self.rivers]

    def _deps(self, p: Frame):
        return [f for f, b in zip(self.departements, self._dep_box) if _overlaps(b, p.box)]

    def defs(self, p: Frame) -> str:
        """Département and river geometry, defined once and drawn with <use> (fill below, lines above the data)."""
        dep = "".join(_polygon_d(f["geometry"], p) for f in self._deps(p))
        riv = "".join(_line(c, p, False) for f, b in zip(self.rivers, self._riv_box) if _overlaps(b, p.box)
                      for c in f["geometry"]["coordinates"])
        return (f'<defs><path id="dep" d="{dep}"/><path id="riv" d="{riv}"/>'
                '<clipPath id="land"><use href="#dep"/></clipPath></defs>')

    def land(self) -> str:
        return f'<use href="#dep" fill="{LAND}"/>'

    def filled(self, p: Frame, fill: Callable[[str], str]) -> str:
        """Départements filled one by one (chapter 1), with their white lines."""
        return "".join(f'<path d="{_polygon_d(f["geometry"], p)}" fill="{fill(str(f["properties"]["code"]))}" '
                       f'stroke="{LINE}" stroke-width="0.6"/>' for f in self._deps(p))

    def context(self, p: Frame, cities: bool = True, outlines: bool = True) -> str:
        """White département lines, rivers and city labels, drawn over the data."""
        out = [f'<use href="#dep" fill="none" stroke="{LINE}" stroke-width="0.6"/>'] if outlines else []
        out.append(f'<use href="#riv" fill="none" stroke="{RIVER}" stroke-width="1" stroke-linejoin="round" '
                   'clip-path="url(#land)"/>')
        if cities:
            for name, lon, lat in self.cities:
                x, y = p(lon, lat)
                if 0 <= x <= p.w and 0 <= y <= p.h:
                    out.append(f'<circle cx="{_f(x)}" cy="{_f(y)}" r="2.5" fill="{INK}"/>')
                    out.append(_text(x + 5, y - 4, name, 12, weight=600, halo=True))
        return "".join(out)


def _clip(p: Frame, body: str, cid: str) -> str:
    return (f'<clipPath id="{cid}"><rect width="{_f(p.w)}" height="{_f(p.h)}"/></clipPath>'
            f'<g clip-path="url(#{cid})">{body}</g>')


def _water(snap: Snapshot) -> pd.DataFrame:
    units = {m["name"]: m["unit"] for m in snap.matrices}
    water = snap.features.loc[snap.features["matrix"].map(units) == WATER_UNIT,
                              ["location_id", "matrix", "lon", "lat", "pfas_sum"]].copy()
    water["level"] = levels(water["pfas_sum"].to_numpy(), snap.thresholds["water"])
    return water


def _cells(p: Frame, lon, lat, level, faded: np.ndarray | None = None) -> str:
    """~CELL_KM squares, each at the highest level that at least REACH of its samples reach (as départements).

    `faded` (per sample): a cell is drawn faded unless at least REACH of its samples are not faded.
    Drawn on an integer grid scaled by the cell size, with relative moves, so each cell costs a few bytes.
    """
    c = p.km(CELL_KM)
    x, y = p(lon, lat)
    lv = np.asarray(level)
    frame = pd.DataFrame({"i": np.floor(x / c).astype(int), "j": np.floor(y / c).astype(int),
                          "r2": lv >= 2, "r3": lv >= 3, "r4": lv >= 4,
                          "stand": True if faded is None else ~np.asarray(faded, dtype=bool)})
    cells = frame.groupby(["i", "j"]).mean().reset_index()
    cells["level"] = 1 + (cells[["r2", "r3", "r4"]] >= REACH).sum(axis=1)  # reach shares fall with the level
    cells["faded"] = cells["stand"] < REACH
    out = []
    for (lv_, fade), g in cells.groupby(["level", "faded"]):
        i, j = g["i"].to_numpy(), g["j"].to_numpy()
        di, dj = np.diff(i, prepend=0), np.diff(j, prepend=0)  # after "z" the pen is back at the cell's corner
        d = "".join(f"m{a} {b}h1v1h-1z" for a, b in zip(di, dj))
        opacity = ' fill-opacity="0.3"' if fade else ""
        out.append(f'<path d="{d}" fill="{LEVEL[int(lv_)]}"{opacity}/>')
    return f'<g transform="scale({c:.4f})">{"".join(out)}</g>'


def _panel(x: float, y: float, w: float, h: float) -> str:
    """White backing for a legend or key over the map."""
    return f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}" rx="2" fill="#fff" fill-opacity="0.88"/>'


def _legend_levels(x: float, y: float, t: dict, note: str = "") -> str:
    labels = t["levels"]
    out = [_panel(x - 6, y - 6, 210 if note else 132, 18 * len(labels) + (24 if note else 6))]
    if note:
        out.append(_text(x, y + 18 * len(labels) + 10, note, 12, fill=INK_DIM))
    for k, label in enumerate(labels):
        out.append(f'<rect x="{_f(x)}" y="{_f(y + k * 18)}" width="12" height="12" fill="{LEVEL[k + 1]}"/>')
        out.append(_text(x + 18, y + k * 18 + 10.5, label, 12))
    return "".join(out)


def _facility_marks(p: Frame, fac: pd.DataFrame) -> str:
    """Likely users as small rings under known users (diamonds) under producers (squares)."""
    out = []
    for cls in (2, 1, 0):
        rows = fac[fac["class"] == cls]
        x, y = p(rows["lon"], rows["lat"])
        keep = (x >= 0) & (x <= p.w) & (y >= 0) & (y <= p.h)
        out.append(_marks(cls, x[keep], y[keep]))
    return "".join(out)


def _marks(cls: int, x, y) -> str:
    if cls == 2:
        d = "".join(f"M{_f(a - 2)} {_f(b)}a2 2 0 1 0 4 0a2 2 0 1 0-4 0" for a, b in zip(x, y))
        return f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="0.8" stroke-opacity="0.7"/>'
    if cls == 1:
        d = "".join(f"M{_f(a)} {_f(b - 5)}l5 5-5 5-5-5z" for a, b in zip(x, y))
        return f'<path d="{d}" fill="{INK}" stroke="{LINE}" stroke-width="1"/>'
    d = "".join(f"M{_f(a - 5)} {_f(b - 5)}h10v10h-10z" for a, b in zip(x, y))
    return f'<path d="{d}" fill="{INK}" stroke="{LINE}" stroke-width="1.2"/>'


def _facility_key(x: float, y: float, t: dict) -> str:
    out = [_panel(x - 6, y - 14, 136, 66)]
    for k, (cls, label) in enumerate(((0, t["site"]), (1, t["known"]), (2, t["likely"]))):
        cy = y + k * 20
        out.append(_marks(cls, [x + 6], [cy]))
        out.append(_text(x + 18, cy + 4, label, 12))
    return "".join(out)


def _local_box(lon: float, lat: float, km: float) -> tuple[float, float, float, float]:
    dlat = km / KM_PER_DEG
    dlon = dlat / math.cos(math.radians(lat))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def _rings(p: Frame, lon: float, lat: float, kms) -> str:
    x, y = p(lon, lat)
    out = []
    for km in kms:
        r = p.km(km)
        out.append(f'<circle cx="{_f(x)}" cy="{_f(y)}" r="{_f(r)}" fill="none" stroke="{INK}" stroke-width="1.2" '
                   f'stroke-dasharray="4 3"/>')
        out.append(_text(x + r * 0.71 + 3, y - r * 0.71 - 3, f"{km:g} km", 11, fill=INK_DIM, halo=True))
    return "".join(out)


def _local_dots(p: Frame, water: pd.DataFrame) -> str:
    """One dot per location, coloured by its highest water level."""
    best = water.groupby("location_id").agg(lon=("lon", "first"), lat=("lat", "first"), level=("level", "max"))
    x, y = p(best["lon"], best["lat"])
    keep = (x >= 0) & (x <= p.w) & (y >= 0) & (y <= p.h)
    out = []
    for lv in (1, 2, 3, 4):
        sel = keep & (best["level"].to_numpy() == lv)
        d = "".join(f"M{_f(a - 3)} {_f(b)}a3 3 0 1 0 6 0a3 3 0 1 0-6 0" for a, b in zip(x[sel], y[sel]))
        if d:
            out.append(f'<path d="{d}" fill="{LEVEL[lv]}" stroke="{LINE}" stroke-width="0.6"/>')
    return "".join(out)


# ----------------------------------------------------------------------------------------------------------------
# Chapters
# ----------------------------------------------------------------------------------------------------------------

def _c1(snap: Snapshot, story: dict, geo: Geo, t: dict) -> bytes:
    p = Frame(FRANCE, 600, 600)
    lv = {d["code"]: d["level"] for d in story["departements"]}

    def fill(code: str) -> str:
        if code not in lv:
            return LAND
        return NO_DATA if lv[code] is None else LEVEL[lv[code]]

    body = geo.defs(p) + geo.filled(p, fill) + geo.context(p, outlines=False) + _legend_levels(14, 470, t) + \
        f'<rect x="14" y="542" width="12" height="12" fill="{NO_DATA}"/>' + _text(32, 552.5, t["no_samples"], 12)
    return _svg(p.w, p.h, t["t1"], body)


def _c2(snap: Snapshot, story: dict, geo: Geo, water: pd.DataFrame, t: dict) -> bytes:
    p = Frame(FRANCE, 600, 600)
    cells = _cells(p, water["lon"], water["lat"], water["level"], faded=water["level"].to_numpy() == 1)
    body = geo.defs(p) + geo.land() + cells + geo.context(p) + _legend_levels(14, 470, t, t["faded_none"])
    return _svg(p.w, p.h, t["t2"], body)


def _c3(snap: Snapshot, story: dict, geo: Geo, water: pd.DataFrame, t: dict) -> bytes:
    names = {v: k for k, v in KEYS.items()}
    p = Frame(FRANCE, 600, 600, pad=9)  # drawn at 600 and scaled to 400 per panel, so the geometry is shared
    panels = [geo.defs(p)]
    for i, key in enumerate(("surface", "ground", "drinking")):
        rows = water[water["matrix"] == names[key]]
        inner = geo.land() + _cells(p, rows["lon"], rows["lat"], rows["level"]) + geo.context(p, cities=False)
        panels.append(f'<g transform="translate({i * 400 + 6} 34) scale({388 / 600:.4f})">{inner}</g>')
        panels.append(_text(i * 400 + 200, 22, t[key], 17, "middle", 600))
    return _svg(1200, 434, t["t3"], "".join(panels))


def _c4(snap: Snapshot, story: dict, geo: Geo, t: dict) -> bytes:
    p = Frame(FRANCE, 600, 600)
    body = geo.defs(p) + geo.land() + geo.context(p, cities=False) + _facility_marks(p, snap.facilities) + _facility_key(16, 520, t)
    return _svg(p.w, p.h, t["t4"], body)


def _producer(snap: Snapshot, story: dict) -> tuple[float, float, str] | None:
    if story.get("hotspot"):
        h = story["hotspot"]
        return h["lon"], h["lat"], f"{h['name']}, {h['city']}"
    rows = snap.facility_table.loc[snap.facilities["class"].to_numpy() == 0]
    if rows.empty:
        return None
    r = rows.iloc[0]
    return float(r["lon"]), float(r["lat"]), f"{r['name']}, {r['city']}"


def _c5(snap: Snapshot, story: dict, geo: Geo, water: pd.DataFrame, t: dict) -> bytes:
    bands = tuple(zip(t["bands"], ("le5", "5_25", "25_50", "gt50")))
    shares = [story["distance"][k]["detection_share"] for _, k in bands]
    top = max(max(shares), 0.01)
    out = [_text(16, 40, t["c5a"], 15, weight=600),
           _text(16, 60, t["c5b"], 13, fill=INK_DIM)]
    for k, ((label, _), s) in enumerate(zip(bands, shares)):
        y = 100 + k * 64
        out.append(_text(16, y, label, 14))
        out.append(f'<rect x="16" y="{y + 10}" width="{_f(300 * s / top)}" height="22" fill="{INK}"/>')
        out.append(_text(16 + 300 * s / top + 8, y + 27, f"{round(100 * s)}%", 15, weight=600))
    site = _producer(snap, story)
    if site:
        lon, lat, name = site
        p = Frame(_local_box(lon, lat, 58), 420, 420, pad=0)
        inner = geo.defs(p) + geo.land() + geo.context(p) + _local_dots(p, water) + _rings(p, lon, lat, (5, 25, 50)) + \
            _marks(0, *[np.atleast_1d(v) for v in p(lon, lat)])
        out.append(f'<g transform="translate(460 0)">{_clip(p, inner, "c5clip")}'
                   f'<rect width="420" height="420" fill="none" stroke="{INK_DIM}"/></g>')
        out.append(_text(880, 440, name, 12, "end", fill=INK_DIM))
    return _svg(896, 450, t["t5"],
                "".join(out))


def _c6(snap: Snapshot, story: dict, geo: Geo, t: dict) -> bytes:
    years = story["years"]
    w, h, left, right, base, height = 820, 380, 56, 56, 320, 260
    if not years:
        return _svg(w, h, t["t6_none"], "")
    top = max(y["samples"] for y in years)
    step = (w - left - right) / len(years)
    out = [f'<line x1="{left}" y1="{base}" x2="{w - right}" y2="{base}" stroke="{INK_DIM}"/>']
    for i, y in enumerate(years):
        bh = height * y["samples"] / top
        out.append(f'<rect x="{_f(left + i * step + step * 0.15)}" y="{_f(base - bh)}" width="{_f(step * 0.7)}" '
                   f'height="{_f(bh)}" fill="{NO_DATA}"/>')
        if i % 2 == 0 or i == len(years) - 1:
            out.append(_text(left + (i + 0.5) * step, base + 18, str(y["year"]), 12, "middle"))
    pts = " ".join(f"{_f(left + (i + 0.5) * step)},{_f(base - height * y['detection_share'])}" for i, y in enumerate(years))
    out.append(f'<polyline points="{pts}" fill="none" stroke="{LEVEL[4]}" stroke-width="2.5" stroke-linejoin="round"/>')
    out.append(_text(left - 8, base - height + 4, f"{top:,}".replace(",", t["thousands"]), 12, "end", fill=INK_DIM))
    out.append(_text(left - 8, base + 4, "0", 12, "end", fill=INK_DIM))
    out.append(_text(w - right + 8, base - height + 4, "100%", 12, fill=LEVEL[4]))
    out.append(_text(w - right + 8, base + 4, "0%", 12, fill=LEVEL[4]))
    out.append(f'<rect x="{left}" y="20" width="12" height="12" fill="{NO_DATA}"/>' + _text(left + 18, 30.5, t["per_year"], 12))
    out.append(f'<line x1="{left + 150}" y1="26" x2="{left + 168}" y2="26" stroke="{LEVEL[4]}" stroke-width="2.5"/>'
               + _text(left + 174, 30.5, t["share"], 12))
    return _svg(w, h, t["t6"], "".join(out))


def _c7(snap: Snapshot, story: dict, geo: Geo, water: pd.DataFrame, t: dict) -> bytes | None:
    hot = story.get("hotspot")
    if not hot:
        return None
    p = Frame(_local_box(hot["lon"], hot["lat"], 15), 600, 600, pad=0)
    x, y = p(hot["lon"], hot["lat"])
    inner = geo.defs(p) + geo.land() + geo.context(p) + _local_dots(p, water) + _facility_marks(p, snap.facilities) + \
        _rings(p, hot["lon"], hot["lat"], (5,)) + _text(float(x), float(y) - 12, hot["name"], 14, "middle", 600, halo=True)
    body = _clip(p, inner, "c7clip") + _legend_levels(14, 520, t)
    return _svg(p.w, p.h, t["t7"].format(name=hot["name"], city=hot["city"]), body)


def _c8(snap: Snapshot, story: dict, geo: Geo, t: dict) -> bytes:
    water_codes = [m["code"] for m in snap.matrices if m["unit_group"] == "water"]
    s = snap.samples[snap.samples["matrix"].isin(water_codes) & snap.samples["predicted"].notna()]
    loc = snap.locations.iloc[s["location"].to_numpy()]
    value, pred = s["value"].to_numpy(dtype=float), s["predicted"].to_numpy(dtype=float)
    miss = math.log(story["model"]["typical_factor"] or 1.0)
    hit = np.abs(np.log1p(value) - np.log1p(pred)) <= miss  # same error as web/src/workers/filter.ts
    p = Frame(FRANCE, 600, 600)
    cells = _cells(p, loc["lon"], loc["lat"], levels(value, snap.thresholds["water"]), faded=hit)
    f = f"{story['model']['typical_factor']:.1f}".replace(".0", "").replace(".", t["decimal"])
    note = t["faded_model"].format(f=f)
    body = geo.defs(p) + geo.land() + cells + geo.context(p) + _legend_levels(14, 470, t, note)
    return _svg(p.w, p.h, t["t8"], body)


def build_figures(snap: Snapshot, story: dict, geo_dir: Path | str, lang: str = "en") -> dict[str, bytes]:
    """Chapter id -> SVG bytes in `lang`. c7 is absent without a hotspot; chapter 9 has no figure."""
    geo, water, t = Geo(geo_dir), _water(snap), TEXT[lang]
    out = {
        "c1": _c1(snap, story, geo, t), "c2": _c2(snap, story, geo, water, t), "c3": _c3(snap, story, geo, water, t),
        "c4": _c4(snap, story, geo, t), "c5": _c5(snap, story, geo, water, t), "c6": _c6(snap, story, geo, t),
        "c7": _c7(snap, story, geo, water, t), "c8": _c8(snap, story, geo, t),
    }
    return {k: v for k, v in out.items() if v is not None}
