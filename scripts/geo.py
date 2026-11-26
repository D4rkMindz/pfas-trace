"""Download geo assets for the UI (départements, communes, glyphs). `--verify` checks them."""
import json
import sys
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "web" / "public"
DEP_URL = "https://raw.githubusercontent.com/gregoiredavid/france-geojson/master/departements-version-simplifiee.geojson"
COM_URL = "https://geo.api.gouv.fr/communes?fields=nom,code,centre,codeDepartement&format=json"
GLYPH_URL = "https://protomaps.github.io/basemaps-assets/fonts/{stack}/{rng}.pbf"
STACKS = ["Noto Sans Regular", "Noto Sans Medium"]
RANGES = ["0-255", "256-511", "512-767", "768-1023", "1024-1279"]


def mainland(code: str) -> bool:
    return code in ("2A", "2B") or (code.isdigit() and 1 <= int(code) <= 95)


def rnd(c):
    return [rnd(x) for x in c] if isinstance(c[0], list) else [round(c[0], 4), round(c[1], 4)]


def get(url: str) -> requests.Response:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r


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
    for s in STACKS:
        (OUT / "glyphs" / s).mkdir(parents=True, exist_ok=True)
        for r in RANGES:
            (OUT / "glyphs" / s / f"{r}.pbf").write_bytes(get(GLYPH_URL.format(stack=s, rng=r)).content)
    (geo / "SOURCES.md").write_text(
        "# Sources\n\n"
        f"- departements.geojson: {DEP_URL} (gregoiredavid/france-geojson, Licence Ouverte / Etalab)\n"
        f"- communes.json: {COM_URL} (geo.api.gouv.fr, Licence Ouverte / Etalab)\n"
        "- glyphs: https://protomaps.github.io/basemaps-assets/ (Noto Sans, SIL OFL)\n")


def verify() -> int:
    errs = []
    deps = json.loads((OUT / "geo" / "departements.geojson").read_text())["features"]
    if len(deps) != 96:
        errs.append(f"{len(deps)} departements, expected 96")
    n = len(json.loads((OUT / "geo" / "communes.json").read_text()))
    if n <= 34000:
        errs.append(f"only {n} communes")
    for s in STACKS:
        for r in RANGES:
            p = OUT / "glyphs" / s / f"{r}.pbf"
            if not p.is_file() or p.stat().st_size == 0:
                errs.append(f"missing/empty {p}")
    print("\n".join(errs) or f"ok: {len(deps)} departements, {n} communes")
    return 1 if errs else 0


if __name__ == "__main__":
    if "--verify" in sys.argv:
        sys.exit(verify())
    build()
