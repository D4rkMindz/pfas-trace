import asyncio
import io
import json
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient
from fixtures.make_snapshot import make_fixture, repos_for

from pfas_trace.api import app as app_mod
from pfas_trace.api import story as story_mod
from pfas_trace.api.app import create_app
from pfas_trace.api.snapshot import SnapshotStore
from pfas_trace.model.serving import Champion


def _store(root):
    return SnapshotStore(repos_for(root), root / "geo", lambda: Champion.load("pfas-trace", "champion"), lambda: "1")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_fixture(tmp_path_factory.mktemp("fixture"))


@pytest.fixture(scope="module")
def client(root):
    store = _store(root)
    app = create_app(store)
    asyncio.run(store.check())
    return TestClient(app)


GOOD = {"lat": 45.0, "lon": 2.0, "matrix": "Surface water", "year": 2020}


def test_starting(root):
    c = TestClient(create_app(_store(root)))
    assert c.get("/api/health").json() == {"status": "starting", "versions": {}}
    for url in ("/api/meta", "/api/story", "/api/story/c1.svg", "/api/places/0", "/api/predict", "/api/data/samples.arrow", "/api/facilities/0"):
        r = c.get(url, params=GOOD if "predict" in url else None)
        assert (r.status_code, r.json()) == (503, {"status": "starting"})


def test_health_meta_story(client):
    assert client.get("/api/health").json()["status"] == "ok"
    m = client.get("/api/meta").json()
    assert set(m) == {"thresholds", "matrices", "source_groups", "departements", "champion"}
    assert m["champion"]["test_rmse"] == 1.0 and m["champion"]["test_r2"] == 0.5  # from the MLflow run, via the story pass
    assert set(m["matrices"][0]) == {"code", "name", "unit", "unit_group"}
    assert set(m["thresholds"]) == {"water", "solid"} and len(m["departements"]) == 4
    s = client.get("/api/story")
    assert s.status_code == 200 and s.json()["model"]["rmse"] == 1.0


def test_story_failure_only_hits_story(root, monkeypatch):
    monkeypatch.setattr(story_mod, "champion_evaluation", lambda snap: (_ for _ in ()).throw(RuntimeError("boom")))
    store = _store(root)
    c = TestClient(create_app(store))
    asyncio.run(store.check())
    assert c.get("/api/story").status_code == 503
    assert c.get("/api/health").json()["status"] == "ok"
    assert c.get("/api/meta").json()["champion"]["test_rmse"] is None


def test_story_is_not_recomputed_per_request(root, monkeypatch):
    store = _store(root)
    c = TestClient(create_app(store))
    asyncio.run(store.check())
    monkeypatch.setattr(story_mod, "champion_evaluation", lambda snap: 1 / 0)
    assert c.get("/api/story").status_code == 200


def test_story_figures(client):
    story = client.get("/api/story").json()
    ids = {"c1", "c2", "c3", "c4", "c5", "c6", "c8"} | ({"c7"} if story["hotspot"] else set())
    for chapter in ("c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"):
        r = client.get(f"/api/story/{chapter}.svg")
        if chapter not in ids:
            assert r.status_code == 404
            continue
        assert r.status_code == 200 and r.headers["content-type"] == "image/svg+xml"
        assert r.headers["content-encoding"] == "gzip"
        assert len(r.content) < 150_000 * (2 if chapter == "c3" else 1)  # c3 holds three maps
        assert b"nan" not in r.content.lower() and b"inf" not in r.content.lower()
        svg = ET.fromstring(r.content)
        assert svg.find("{http://www.w3.org/2000/svg}title").text
        assert client.get(f"/api/story/{chapter}.svg", headers={"If-None-Match": r.headers["etag"]}).status_code == 304
    c1 = ET.fromstring(client.get("/api/story/c1.svg").content)
    filled = [e for e in c1.iter("{http://www.w3.org/2000/svg}path") if e.get("stroke") == "#ffffff"]
    assert len(filled) == 4  # one per fixture département
    assert client.get("/api/story/c9.svg").status_code == 404


def test_story_figures_are_not_rebuilt_per_request(root, monkeypatch):
    store = _store(root)
    c = TestClient(create_app(store))
    asyncio.run(store.check())
    monkeypatch.setattr(app_mod, "build_figures", lambda *a: 1 / 0)
    assert c.get("/api/story/c1.svg").status_code == 200


def test_figure_failure_only_hits_figures(root, monkeypatch):
    monkeypatch.setattr(app_mod, "build_figures", lambda *a: 1 / 0)
    store = _store(root)
    c = TestClient(create_app(store))
    asyncio.run(store.check())
    assert c.get("/api/story").status_code == 200
    assert c.get("/api/story/c1.svg").status_code == 503


def test_places(client):
    r = client.get("/api/places/3").json()
    assert set(r) == {"location_id", "name", "city", "departement", "samples", "nearest"}
    assert set(r["departement"]) == {"code", "name"} and r["samples"]
    assert set(r["samples"][0]) == {"date", "matrix", "value", "unit", "level", "predicted"}
    assert len(r["samples"][0]["date"]) == 10 and 1 <= r["samples"][0]["level"] <= 4
    assert set(r["nearest"][0]) == {"facility_id", "name", "city", "category", "type", "source_group", "distance_km"}
    assert len(r["nearest"]) <= 5
    assert client.get("/api/places/99999999").status_code == 404
    assert client.get("/api/places/abc").status_code == 422
    assert client.get("/api/places/-1").status_code == 422


def test_facility(client):
    r = client.get("/api/facilities/0").json()
    assert r["facility_id"] == 0 and set(r["water_within_5km"]) == {"count", "median"}
    assert client.get("/api/facilities/99999").status_code == 404


def test_arrow_and_etag(client):
    for key in ("locations", "samples", "facilities", "split"):
        r = client.get(f"/api/data/{key}.arrow", headers={"Accept-Encoding": "gzip"})
        assert r.headers["content-type"] == "application/vnd.apache.arrow.stream"
        assert r.headers["content-encoding"] == "gzip" and r.headers["cache-control"] == "no-cache"
        table = pa.ipc.open_stream(io.BytesIO(r.content)).read_all()
        assert table.num_rows > 0
        assert client.get(f"/api/data/{key}.arrow", headers={"If-None-Match": r.headers["etag"]}).status_code == 304
    for url in ("/api/health", "/api/meta", "/api/story", "/api/places/1", "/api/facilities/1"):
        etag = client.get(url).headers["etag"]
        assert client.get(url, headers={"If-None-Match": etag}).status_code == 304
        assert client.get(url, headers={"If-None-Match": '"other"'}).status_code == 200


def test_predict_shape_and_cache(client):
    r = client.get("/api/predict", params=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"level", "value", "low", "high", "unit", "p_nonzero", "nearest", "attention", "model_version"}
    assert body["unit"] == "ng/l" and 1 <= body["level"] <= 4 and body["low"] <= body["value"] <= body["high"]
    assert body["p_nonzero"] is None or 0 <= body["p_nonzero"] <= 1
    assert client.get("/api/predict", params=GOOD).json() == body
    assert client.get("/api/predict", params=GOOD, headers={"If-None-Match": r.headers["etag"]}).status_code == 304


@pytest.mark.parametrize("change,error", [
    ({"lat": 10.0}, "outside"), ({"lon": 30.0}, "outside"), ({"lat": "abc"}, "outside"), ({"lat": "nan"}, "outside"),
    ({"matrix": "Mud"}, "matrix"), ({"year": 2009}, "year"), ({"year": 2999}, "year"), ({"year": "x"}, "year")])
def test_predict_422(client, change, error):
    r = client.get("/api/predict", params={**GOOD, **change})
    assert (r.status_code, r.json()) == (422, {"error": error})
    assert "Traceback" not in r.text


def test_predict_missing_param(client):
    assert client.get("/api/predict").status_code == 422


def test_nan_is_null():
    assert json.loads(json.dumps(app_mod.clean({"a": float("nan"), "b": np.float32("inf"), "c": [np.int64(2)], "d": pd.NA}))) == {
        "a": None, "b": None, "c": [2], "d": None}


def test_predict_p95(client):
    rng = np.random.default_rng(1)
    client.get("/api/predict", params=GOOD)  # warm-up
    times = []
    for _ in range(50):
        params = {**GOOD, "lat": rng.uniform(41.5, 51.0), "lon": rng.uniform(-5.0, 9.5)}
        t = time.perf_counter()
        assert client.get("/api/predict", params=params).status_code == 200
        times.append(time.perf_counter() - t)
    p95 = float(np.percentile(times, 95))
    print(f"predict p95 {p95 * 1000:.0f} ms")
    assert p95 < 0.3


def test_story_figure_language(client):
    en, de = client.get("/api/story/c1.svg"), client.get("/api/story/c1.svg?lang=de")
    assert client.get("/api/story/c1.svg?lang=en").content == en.content
    assert b"Nachweisgrenze" in de.content and b"Below detection" not in de.content
    assert b"Below detection" in en.content and b"Nachweisgrenze" not in en.content
    assert en.headers["etag"] != de.headers["etag"]
    assert client.get("/api/story/c1.svg?lang=fr").status_code == 422
