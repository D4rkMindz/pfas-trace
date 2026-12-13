import asyncio
import time

import numpy as np
import pandas as pd
import pytest
from fixtures.make_snapshot import make_fixture, repos_for

from pfas_trace.api.snapshot import (
    NO_DEPT, SnapshotStore, assign_departements, build_snapshot, load_departements, training_split,
)
from pfas_trace.model.preprocessing import train_val_test
from pfas_trace.model.serving import Champion


def _loader():
    return Champion.load("pfas-trace", "champion")


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixture")
    start = time.time()
    make_fixture(root)
    snap = build_snapshot(repos_for(root), root / "geo", _loader)
    assert time.time() - start < 30
    return root, snap


def test_dtypes_and_order(fixture):
    _, snap = fixture
    assert dict(snap.locations.dtypes.astype(str)) == {
        "lon": "float32", "lat": "float32", "dept": "uint8", "name": "object", "city": "object"}
    assert dict(snap.samples.dtypes.astype(str)) == {
        "location": "uint32", "day": "int32", "matrix": "uint8", "value": "float32", "predicted": "float32"}
    assert dict(snap.facilities.dtypes.astype(str)) == {
        "facility_id": "uint32", "lon": "float32", "lat": "float32", "class": "uint8", "group": "uint8"}
    s = snap.samples
    assert (s.sort_values(["location", "day"], kind="mergesort").index == s.index).all()
    assert not s["predicted"].isna().any()
    assert 0.6 < (s["value"] == 0).mean() < 0.8
    assert (snap.locations["dept"] != NO_DEPT).all()
    assert {m["unit_group"] for m in snap.matrices} == {"water", "solid"}
    assert snap.thresholds["water"] == [100, 500] and snap.thresholds["solid"][0] < snap.thresholds["solid"][1]
    assert [d["code"] for d in snap.departements] == ["01", "02", "03", "04"]
    assert snap.source_groups[0].keys() == {"code", "name", "label"}


def test_arrow_streams(fixture):
    import gzip
    import io

    import pyarrow as pa

    _, snap = fixture
    table = pa.ipc.open_stream(io.BytesIO(gzip.decompress(snap.arrow["samples"]))).read_all()
    assert table.num_rows == len(snap.samples) and str(table.schema.field("predicted").type) == "float"
    assert table.column("predicted").null_count == 0


def test_split_stream_follows_the_training_split(fixture):
    import gzip
    import io

    import pyarrow as pa

    _, snap = fixture
    split = pa.ipc.open_stream(io.BytesIO(gzip.decompress(snap.arrow["split"]))).read_all().column("split").to_numpy()
    assert len(split) == len(snap.samples)
    _, val, test = train_val_test(snap.features)
    location = snap.samples["location"].to_numpy()
    assert set(location[split == 2]) == set(test["location_id"])  # still aligned after samples are sorted
    assert set(split) == {0, 2}  # the fixture champion is sklearn: its validation stations count as train
    torch_split = training_split(snap.features, "facility_tokens")
    assert set(snap.features["name"][torch_split == 1]) == set(val["name"])


def test_dept_outside_is_255(fixture):
    root, _ = fixture
    _, shapes = load_departements(root / "geo")
    got = assign_departements(np.array([0.0, 2.0]), np.array([0.0, 44.0]), shapes)
    assert got[0] == NO_DEPT and got[1] != NO_DEPT


def test_etag_changes_when_table_rewritten(fixture, tmp_path):
    root, snap = fixture
    repos = repos_for(root)
    frame = repos.predictions.predictions()
    time.sleep(0.01)
    repos.predictions.write(frame)
    assert build_snapshot(repos, root / "geo", _loader).etag != snap.etag


def test_store_not_ready_then_ready_then_keeps_snapshot_on_failure(fixture):
    root, _ = fixture
    repos = repos_for(root)
    calls = {"fail": False}

    def loader():
        if calls["fail"]:
            raise RuntimeError("boom")
        return _loader()

    store = SnapshotStore(repos, root / "geo", loader, lambda: _loader().version, poll_seconds=0.01)
    assert store.current is None

    async def run():
        await store.check()
        first = store.current
        assert first is not None
        await store.check()
        assert store.current is first  # nothing changed: no rebuild
        calls["fail"] = True
        frame = repos.predictions.predictions()
        time.sleep(0.01)
        repos.predictions.write(frame)  # version changed, rebuild fails
        await store.check()
        assert store.current is first

    asyncio.run(run())
