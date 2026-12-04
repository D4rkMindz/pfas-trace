"""Download geo assets for the UI (départements, communes, glyphs, basemap sprite). `--verify` checks them."""
import json
import sys
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "web" / "public"
DEP_URL = "https://raw.githubusercontent.com/gregoiredavid/france-geojson/master/departements-version-simplifiee.geojson"
COM_URL = "https://geo.api.gouv.fr/communes?fields=nom,code,centre,codeDepartement&format=json"
GLYPH_URL = "https://protomaps.github.io/basemaps-assets/fonts/{stack}/{rng}.pbf"
SPRITE_URL = "https://protomaps.github.io/basemaps-assets/sprites/v4/{name}"
RIVER_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_rivers_lake_centerlines.geojson"
# Mainland France plus a margin (lon_min, lat_min, lon_max, lat_max); rivers crossing it are kept whole.
BBOX = (-5.5, 41.2, 9.8, 51.2)
# Every stack and range the protomaps style asks for in France; a missing one falls back to index.html and breaks labels.
STACKS = ["Noto Sans Regular", "Noto Sans Medium", "Noto Sans Italic"]
RANGES = ["0-255", "256-511", "512-767", "768-1023", "1024-1279", "8192-8447"]
SPRITES = ["light.json", "light.png", "light@2x.json", "light@2x.png"]


def mainland(code: str) -> bool:
    return code in ("2A", "2B") or (code.isdigit() and 1 <= int(code) <= 95)


def rnd(c):
    return [rnd(x) for x in c] if isinstance(c[0], list) else [round(c[0], 4), round(c[1], 4)]


def get(url: str) -> requests.Response:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r


def rivers() -> list[dict]:
    """Natural Earth river centrelines that touch mainland France, rounded like the other assets."""
    def lines(g):
        return [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]

    def inside(line):
        return any(BBOX[0] <= x <= BBOX[2] and BBOX[1] <= y <= BBOX[3] for x, y in line)

    out = []
    for f in get(RIVER_URL).json()["features"]:
        keep = [rnd(c) for c in lines(f["geometry"]) if inside(c)]
        if keep:
            out.append({"type": "Feature", "properties": {"name": f["properties"].get("name")},
                        "geometry": {"type": "MultiLineString", "coordinates": keep}})
    return out


def build() -> None:
    geo = OUT / "geo"
    geo.mkdir(parents=True, exist_ok=True)
    fc = get(DEP_URL).json()
    feats = []
    for f in fc["features"]:
        p = f["properties"]
        if mainland(p["code"]):
            g = f["geometry"]
            feats.append({"type": "Feature", "properties": {"code": p["code"], "nom": p["nom"]},
                          "geometry": {"type": g["type"], "coordinates": rnd(g["coordinates"])}})
    (geo / "departements.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":"), ensure_ascii=False))
    rows = [[c["nom"], *rnd(c["centre"]["coordinates"]), c["codeDepartement"]]
            for c in get(COM_URL).json() if c.get("centre") and mainland(c["codeDepartement"])]
    (geo / "communes.json").write_text(json.dumps(rows, separators=(",", ":"), ensure_ascii=False))
    (geo / "rivers.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": rivers()}, separators=(",", ":"), ensure_ascii=False))
    for s in STACKS:
        (OUT / "glyphs" / s).mkdir(parents=True, exist_ok=True)
        for r in RANGES:
            (OUT / "glyphs" / s / f"{r}.pbf").write_bytes(get(GLYPH_URL.format(stack=s, rng=r)).content)
    (OUT / "sprites").mkdir(exist_ok=True)
    for name in SPRITES:
        (OUT / "sprites" / name).write_bytes(get(SPRITE_URL.format(name=name)).content)
    (geo / "SOURCES.md").write_text(
        "# Sources\n\n"
        f"- departements.geojson: {DEP_URL} (gregoiredavid/france-geojson, Licence Ouverte / Etalab)\n"
        f"- communes.json: {COM_URL} (geo.api.gouv.fr, Licence Ouverte / Etalab)\n"
        f"- rivers.geojson: {RIVER_URL} (Natural Earth, public domain)\n"
        "- glyphs: https://protomaps.github.io/basemaps-assets/ (Noto Sans, SIL OFL)\n"
        "- sprites: https://protomaps.github.io/basemaps-assets/ (protomaps/basemaps-assets, sprites v4 light)\n")


def verify() -> int:
    errs = []
    deps = json.loads((OUT / "geo" / "departements.geojson").read_text())["features"]
    if len(deps) != 96:
        errs.append(f"{len(deps)} departements, expected 96")
    n = len(json.loads((OUT / "geo" / "communes.json").read_text()))
    if n <= 34000:
        errs.append(f"only {n} communes")
    rv = OUT / "geo" / "rivers.geojson"
    if not rv.is_file() or len(json.loads(rv.read_text())["features"]) < 10:
        errs.append("missing or near-empty rivers.geojson")
    for s in STACKS:
        for r in RANGES:
            p = OUT / "glyphs" / s / f"{r}.pbf"
            if not p.is_file() or p.stat().st_size == 0:
                errs.append(f"missing/empty {p}")
    errs += [f"missing/empty sprite {n}" for n in SPRITES
             if not (OUT / "sprites" / n).is_file() or (OUT / "sprites" / n).stat().st_size == 0]
    print("\n".join(errs) or f"ok: {len(deps)} departements, {n} communes")
    return 1 if errs else 0


if __name__ == "__main__":
    if "--verify" in sys.argv:
        sys.exit(verify())
    build()
