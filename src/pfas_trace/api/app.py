"""The read-only web API (§8.2, §8.4)."""
from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
import logging
import math
from collections import OrderedDict
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from pfas_trace.api import story as story_mod
from pfas_trace.api.figures import LANGS, build_figures
from pfas_trace.api.snapshot import NO_DEPT, WATER_UNIT, Snapshot, SnapshotStore, assign_departements, load_departements

log = logging.getLogger(__name__)
CACHE_SIZE, FIRST_YEAR, NEAR_KM = 512, 2010, 5.0
# split.arrow: the training split per row of samples.arrow, fetched only by the #dev map.
ARROW = {"locations": "locations.arrow", "samples": "samples.arrow", "facilities": "facilities.arrow", "split": "split.arrow"}


def clean(o):
    """JSON-safe copy: numpy scalars to Python, NaN, inf and pd.NA to None."""
    if o is pd.NA:
        return None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def _levels(values, group, snap: Snapshot) -> np.ndarray:
    return story_mod.levels(np.asarray(values, dtype=float), snap.thresholds[group])


def _nearest(snap: Snapshot, tokens: pd.DataFrame, n: int = 5) -> list[dict]:
    rows = tokens.sort_values("rank").head(n)
    fac = snap.facility_table.set_index("facility_id")
    return [{"facility_id": int(r.facility_id), "name": fac.at[r.facility_id, "name"], "city": fac.at[r.facility_id, "city"],
             "category": r.category, "type": r.type, "source_group": r.source_group, "distance_km": float(r.distance_km)}
            for r in rows.itertuples()]


def create_app(store: SnapshotStore) -> FastAPI:
    app = FastAPI(title="PFAS trace", docs_url=None, redoc_url=None, openapi_url=None)
    # story: (etag, bytes, metrics); figures: (etag, {(chapter, lang): gzip-encoded SVG})
    state = {"story": None, "figures": None, "building": None, "cache": OrderedDict(), "cache_etag": None, "shapes": None}

    # The story (and the champion's MLflow metrics) is computed once per swapped-in snapshot, never per request.
    original_check = store.check

    async def check() -> None:
        before = store.current
        await original_check()
        snap = store.current
        if snap is None or snap is before:
            return
        state["building"] = snap.etag  # story and figures answer "starting" until they are built
        try:
            evaluation = await asyncio.to_thread(story_mod.champion_evaluation, snap)
            body = clean(await asyncio.to_thread(story_mod.build_story, snap, evaluation))
        except Exception:
            log.exception("Building the story failed; /api/story answers 503")
            state.update(story=None, figures=None, building=None)
            return
        try:  # before the story goes out, so the page never asks for a figure that is not there yet
            done = {}
            for lang in LANGS:
                figures = await asyncio.to_thread(build_figures, snap, body, store._geo_dir, lang)
                done.update({(k, lang): gzip.compress(v, compresslevel=6) for k, v in figures.items()})
            state["figures"] = (snap.etag, done)
        except Exception:
            log.exception("Building the story figures failed; /api/story/<chapter>.svg answers 503")
            state["figures"] = None
        state["story"] = (snap.etag, json.dumps(body).encode(), evaluation[0])
        state["building"] = None

    store.check = check

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(store.start())
        yield
        task.cancel()

    app.router.lifespan_context = lifespan

    def starting() -> JSONResponse:
        return JSONResponse({"status": "starting"}, status_code=503)

    def reply(request: Request, snap: Snapshot, body, etag: str | None = None, headers: dict | None = None,
              media: str = "application/json") -> Response:
        tag = f'"{etag or snap.etag}"'
        head = {"ETag": tag, "Cache-Control": "no-cache", **(headers or {})}
        sent = {t.strip().removeprefix("W/") for t in request.headers.get("if-none-match", "").split(",")}
        if tag in sent or "*" in sent:
            return Response(status_code=304, headers=head)
        if not isinstance(body, bytes):
            body = json.dumps(clean(body)).encode()
        return Response(body, media_type=media, headers=head)

    def error(code: str, status: int) -> JSONResponse:
        return JSONResponse({"error": code}, status_code=status)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError):
        field = exc.errors()[0]["loc"][-1] if exc.errors() else ""
        return error({"matrix": "matrix", "year": "year", "lat": "outside", "lon": "outside"}.get(field, "invalid"), 422)

    @app.exception_handler(Exception)
    async def crashed(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return error("internal", 500)

    @app.get("/api/health")
    async def health(request: Request):
        snap = store.current
        if snap is None:
            return JSONResponse({"status": "starting", "versions": {}})
        return reply(request, snap, {"status": "ok", "versions": snap.versions})

    def arrow_route(key: str, name: str) -> None:
        @app.get(f"/api/data/{name}")
        async def data(request: Request):
            snap = store.current
            if snap is None:
                return starting()
            return reply(request, snap, snap.arrow[key], media="application/vnd.apache.arrow.stream",
                         headers={"Content-Encoding": "gzip"})

    for key, name in ARROW.items():
        arrow_route(key, name)

    @app.get("/api/meta")
    async def meta(request: Request):
        snap = store.current
        if snap is None:
            return starting()
        story = state["story"] if state["story"] and state["story"][0] == snap.etag else None
        metrics = story[2] if story else {}
        c = snap.champion
        body = {"thresholds": snap.thresholds, "matrices": snap.matrices, "source_groups": snap.source_groups,
                "departements": snap.departements,
                "champion": {"version": c.version, "run_name": c.run_name, "family": c.family,
                             "test_rmse": metrics.get("rmse"), "test_r2": metrics.get("r2")}}
        return reply(request, snap, body, etag=snap.etag + ("-m" if story else ""))

    @app.get("/api/story")
    async def story(request: Request):
        snap = store.current
        if snap is None:
            return starting()
        cached = state["story"]
        if cached is None or cached[0] != snap.etag:
            if state["building"] == snap.etag:
                return starting()
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return reply(request, snap, cached[1])

    @app.get("/api/story/{chapter}.svg")
    async def story_figure(request: Request, chapter: str, lang: Literal["en", "de"] = "en"):
        snap = store.current
        if snap is None:
            return starting()
        cached = state["figures"]
        if cached is None or cached[0] != snap.etag:
            if state["building"] == snap.etag:
                return starting()
            return JSONResponse({"status": "unavailable"}, status_code=503)
        if (chapter, lang) not in cached[1]:
            return error("not_found", 404)
        return reply(request, snap, cached[1][chapter, lang], etag=f"{snap.etag}-{lang}", media="image/svg+xml", headers={"Content-Encoding": "gzip"})

    @app.get("/api/places/{location_id}")
    async def place(request: Request, location_id: int = Path(ge=0, le=2**32)):
        snap = store.current
        if snap is None:
            return starting()
        if location_id >= len(snap.locations):
            return error("not found", 404)
        loc = snap.locations.iloc[location_id]
        s = snap.samples[snap.samples["location"] == location_id]
        group = np.array([m["unit_group"] for m in snap.matrices])[s["matrix"].to_numpy()]
        level = np.zeros(len(s), dtype=int)
        for g in snap.thresholds:
            level[group == g] = _levels(s["value"].to_numpy()[group == g], g, snap)
        dates = (np.datetime64("1970-01-01") + s["day"].to_numpy().astype("timedelta64[D]")).astype(str)
        meta_by = snap.matrices
        samples = [{"date": d, "matrix": meta_by[m]["name"], "value": v, "unit": meta_by[m]["unit"], "level": int(lv),
                    "predicted": p}
                   for d, m, v, lv, p in zip(dates, s["matrix"], s["value"], level, s["predicted"])]
        points = pd.DataFrame({"lat": [float(loc["lat"])], "lon": [float(loc["lon"])]})
        tokens = await run_in_threadpool(snap.index.tokens, points, np.array([location_id]))
        dept = snap.departements[int(loc["dept"])] if loc["dept"] != NO_DEPT else None
        body = {"location_id": location_id, "name": loc["name"], "city": loc["city"],
                "departement": {"code": dept["code"], "name": dept["name"]} if dept else None,
                "samples": samples, "nearest": _nearest(snap, tokens)}
        return reply(request, snap, body)

    @app.get("/api/facilities/{facility_id}")
    async def facility(request: Request, facility_id: int = Path(ge=0, le=2**32)):
        snap = store.current
        if snap is None:
            return starting()
        rows = snap.facility_table[snap.facility_table["facility_id"] == facility_id]
        if rows.empty:
            return error("not found", 404)
        f = rows.iloc[0]
        units = {m["name"]: m["unit"] for m in snap.matrices}
        water = snap.features[snap.features["matrix"].map(units) == WATER_UNIT]
        la1, la2 = np.radians(float(f["lat"])), np.radians(water["lat"].to_numpy(dtype=float))
        a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(
            np.radians(water["lon"].to_numpy(dtype=float) - float(f["lon"])) / 2) ** 2
        near = water["pfas_sum"].to_numpy()[2 * 6371.0 * np.arcsin(np.sqrt(a)) <= NEAR_KM]
        body = {"facility_id": facility_id, "name": f["name"], "city": f["city"], "category": f["category"],
                "type": f["type"], "source_group": f["source_group"] if pd.notna(f["source_group"]) else None,
                "lon": f["lon"], "lat": f["lat"],
                "water_within_5km": {"count": len(near), "median": float(np.median(near)) if len(near) else None}}
        return reply(request, snap, body)

    def predict_sync(snap: Snapshot, lat: float, lon: float, matrix: str, year: int) -> dict:
        points = pd.DataFrame({"lat": [lat], "lon": [lon]})
        frame = pd.concat([points, snap.index.features(points)], axis=1).assign(
            location_id=-1, matrix=matrix, year=year, date=pd.Timestamp(year=year, month=7, day=1))
        tokens = snap.index.tokens(points, np.array([-1]))
        out = snap.champion.predict(frame, tokens).iloc[0]
        unit = next(m for m in snap.matrices if m["name"] == matrix)
        attention = out.get("attention")
        ordered = tokens.sort_values("rank")
        return {"level": int(_levels([out["value"]], unit["unit_group"], snap)[0]), "value": out["value"],
                "low": out["low"], "high": out["high"], "unit": unit["unit"],
                "p_nonzero": out["p_nonzero"], "nearest": _nearest(snap, tokens),
                "attention": None if attention is None else [
                    {"facility_id": int(i), "share": s} for i, s in zip(ordered["facility_id"], attention)],
                "model_version": snap.champion.version}

    @app.get("/api/predict")
    async def predict(request: Request, lat: float = Query(allow_inf_nan=False, ge=-90, le=90),
                      lon: float = Query(allow_inf_nan=False, ge=-180, le=180),
                      matrix: str = Query(max_length=64), year: int = Query()):
        snap = store.current
        if snap is None:
            return starting()
        if state["shapes"] is None:
            state["shapes"] = (await run_in_threadpool(load_departements, store._geo_dir))[1]
        if assign_departements(np.array([lon]), np.array([lat]), state["shapes"])[0] == NO_DEPT:
            return error("outside", 422)
        if matrix not in {m["name"] for m in snap.matrices}:
            return error("matrix", 422)
        if not FIRST_YEAR <= year <= date.today().year:
            return error("year", 422)
        if state["cache_etag"] != snap.etag:
            state["cache"].clear()
            state["cache_etag"] = snap.etag
        key = (round(lat, 4), round(lon, 4), matrix, year)
        cache = state["cache"]
        if key in cache:
            cache.move_to_end(key)
        else:
            cache[key] = await run_in_threadpool(predict_sync, snap, *key)
            if len(cache) > CACHE_SIZE:
                cache.popitem(last=False)
        return reply(request, snap, cache[key], etag=f"{snap.etag}-{hash(key) & 0xffffffff:x}")

    return app


def __getattr__(name: str):
    # uvicorn imports `pfas_trace.api.app:app`; building it lazily keeps imports of this module free of settings and MLflow.
    if name == "app":
        global app
        app = create_app(SnapshotStore.from_settings())
        return app
    raise AttributeError(name)
