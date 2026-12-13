"""Immutable in-memory bundle of the four tables, the département polygons and the champion (§8.1)."""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import io
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from matplotlib.path import Path as MplPath
from pfas_import.domain.features import FacilityIndex

from pfas_trace.model.preprocessing import train_val_test
from pfas_trace.model.serving import Champion
from pfas_trace.repository.facilities import FACILITY_TABLE, FacilityRepository
from pfas_trace.repository.features import (
    FACILITY_TOKENS_TABLE, FEATURE_TABLE, LOCATION_COLUMN, FacilityTokenRepository, FeatureRepository,
)
from pfas_trace.repository.predictions import PredictionRepository
from pfas_trace.storage.base import TableNotFound, TableStorage

log = logging.getLogger(__name__)

NO_DEPT = 255
WATER_UNIT = "ng/l"
WATER_THRESHOLDS = [100.0, 500.0]
CLASSES = {"PFAS production facility": 0, "Known PFAS user": 1, "Presumptive": 2}
FIXED_LABELS = {"producer": "Production facilities", "user": "Known users"}


@dataclass(frozen=True)
class Repos:
    """The tables' storage plus the (possibly separate) prediction repository."""

    storage: TableStorage
    predictions: PredictionRepository

    def versions(self) -> dict[str, str]:
        out = {t: self.storage.version(t) for t in (FEATURE_TABLE, FACILITY_TOKENS_TABLE, FACILITY_TABLE)}
        try:
            out["pfas_predictions"] = self.predictions.version()
        except TableNotFound:
            out["pfas_predictions"] = "none"
        return out


@dataclass(frozen=True)
class Snapshot:
    locations: pd.DataFrame  # index = location_id
    samples: pd.DataFrame
    facilities: pd.DataFrame
    matrices: list[dict]
    source_groups: list[dict]
    departements: list[dict]
    thresholds: dict[str, list[float]]
    champion: Champion = field(repr=False)
    index: FacilityIndex = field(repr=False)
    features: pd.DataFrame = field(repr=False)  # raw pfas_features, for /api/predict neighbours and story
    facility_table: pd.DataFrame = field(repr=False)
    versions: dict[str, str]
    etag: str
    arrow: dict[str, bytes] = field(repr=False)  # gzip-encoded Arrow IPC stream per frame, plus the dev-only "split"


def load_departements(geo_dir: Path | str) -> tuple[list[dict], list[list[tuple[MplPath, list[MplPath]]]]]:
    """([{index, code, name}], polygons per département as (exterior, holes)); MultiPolygon aware."""
    collection = json.loads((Path(geo_dir) / "departements.geojson").read_text())
    meta, shapes = [], []
    for i, feature in enumerate(collection["features"]):
        props, geom = feature["properties"], feature["geometry"]
        meta.append({"index": i, "code": str(props["code"]), "name": str(props["nom" if "nom" in props else "name"])})
        polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        shapes.append([(MplPath(np.asarray(p[0])), [MplPath(np.asarray(h)) for h in p[1:]]) for p in polygons])
    return meta, shapes


def assign_departements(lon: np.ndarray, lat: np.ndarray, shapes) -> np.ndarray:
    """uint8 département index per point, NO_DEPT (255) outside every polygon."""
    points = np.column_stack([lon, lat]).astype(np.float64)
    dept = np.full(len(points), NO_DEPT, dtype=np.uint8)
    for i, polygons in enumerate(shapes):
        for exterior, holes in polygons:
            hit = (dept == NO_DEPT) & exterior.contains_points(points)
            for hole in holes:
                hit &= ~hole.contains_points(points)
            dept[hit] = i
    return dept


def _encode(frame: pd.DataFrame) -> bytes:
    columns = {}
    for name in frame.columns:
        col = frame[name]
        if col.dtype == object or str(col.dtype) == "string":
            columns[name] = pa.array(col.astype(object).where(col.notna(), None), type=pa.string())
        else:
            columns[name] = pa.array(col.to_numpy())  # NaN stays NaN (no from_pandas null mapping)
    sink = io.BytesIO()
    table = pa.table(columns)
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return gzip.compress(sink.getvalue(), compresslevel=6)


def _label(group: str, facilities: pd.DataFrame) -> str:
    if group in FIXED_LABELS:
        return FIXED_LABELS[group]
    rows = facilities.loc[facilities["source_group"] == group]
    names = rows["sector"].fillna(rows["type"]).dropna()
    return str(names.iloc[0]).capitalize() if len(names) else group


def training_split(features: pd.DataFrame) -> np.ndarray:
    """uint8 per feature row: 0 train, 1 validation, 2 test, as `train_val_test` split the champion's training data.

    The split groups by station name, so every row of a name lands on one side. Every family holds the
    validation stations out of the fit (01_Baseline uses them for the green decision).
    """
    fit, val, test = train_val_test(features)
    split_of = {**dict.fromkeys(fit[LOCATION_COLUMN], 0), **dict.fromkeys(val[LOCATION_COLUMN], 1),
                **dict.fromkeys(test[LOCATION_COLUMN], 2)}
    return features[LOCATION_COLUMN].map(split_of).to_numpy(dtype="uint8")


def build_snapshot(repos: Repos, geo_dir: Path | str, champion_loader: Callable[[], Champion]) -> Snapshot:
    versions = repos.versions()
    features = FeatureRepository(repos.storage).features()
    facility_table = FacilityRepository(repos.storage).facilities()
    try:
        predictions = repos.predictions.predictions()
    except TableNotFound:
        predictions = pd.DataFrame(columns=["location_id", "matrix", "year", "value"])
    champion = champion_loader()
    versions["model"] = champion.version

    departements, shapes = load_departements(geo_dir)

    # Locations: dense ids 0..n-1, so the row number is the id.
    first = features.drop_duplicates("location_id").set_index("location_id").sort_index()
    if not (first.index.to_numpy() == np.arange(len(first))).all():
        raise ValueError("location_id is not dense 0..n-1")
    locations = pd.DataFrame({
        "lon": first["lon"].astype("float32"), "lat": first["lat"].astype("float32"),
        "dept": assign_departements(first["lon"].to_numpy(), first["lat"].to_numpy(), shapes),
        "name": first["name"].astype(object), "city": first["city"].astype(object),
    })

    matrix_names = sorted(features["matrix"].unique())
    units = features.drop_duplicates("matrix").set_index("matrix")["unit"]
    matrices = [{"code": i, "name": m, "unit": units[m], "unit_group": "water" if units[m] == WATER_UNIT else "solid"}
                for i, m in enumerate(matrix_names)]
    code_of = {m: i for i, m in enumerate(matrix_names)}

    predicted = features[["location_id", "matrix", "year"]].merge(
        predictions.reindex(columns=["location_id", "matrix", "year", "value", "present"])
        .drop_duplicates(["location_id", "matrix", "year"]),
        on=["location_id", "matrix", "year"], how="left")
    samples = pd.DataFrame({
        "location": features["location_id"].astype("uint32"),
        "day": ((features["date"] - pd.Timestamp("1970-01-01", tz=features["date"].dt.tz)) // pd.Timedelta(days=1)).astype("int32"),
        "matrix": features["matrix"].map(code_of).astype("uint8"),
        "value": features["pfas_sum"].astype("float32"),
        "predicted": predicted["value"].to_numpy(dtype="float32"),
        # 1 where the champion's green label says no PFAS: the predicted map shows it as level 1, like a measured 0
        "absent": (predicted["present"] == False).fillna(False).to_numpy(dtype="uint8"),  # noqa: E712, null stays 0
        "split": training_split(features),
    }).sort_values(["location", "day"], kind="mergesort").reset_index(drop=True)
    split = samples.pop("split")  # served apart, for the #dev map only

    groups = sorted(facility_table["source_group"].dropna().unique())
    group_code = {g: i for i, g in enumerate(groups)}
    facilities = pd.DataFrame({
        "facility_id": facility_table["facility_id"].astype("uint32"),
        "lon": facility_table["lon"].astype("float32"), "lat": facility_table["lat"].astype("float32"),
        "class": facility_table["category"].map(CLASSES).astype("uint8"),
        "group": facility_table["source_group"].map(group_code).fillna(NO_DEPT).astype("uint8"),
    })
    source_groups = [{"code": i, "name": g, "label": _label(g, facility_table)} for i, g in enumerate(groups)]

    solid = features.loc[features["matrix"].map(lambda m: units[m] != WATER_UNIT) & (features["pfas_sum"] > 0), "pfas_sum"]
    t1, t2 = np.quantile(solid, [1 / 3, 2 / 3]) if len(solid) else (0.0, 0.0)
    thresholds = {"water": WATER_THRESHOLDS, "solid": [float(t1), float(t2)]}

    # The column layout is part of the tag: a new served column must not be answered by a browser's cached copy (304).
    layout = {k: list(f.columns) for k, f in {"locations": locations, "samples": samples, "facilities": facilities}.items()}
    etag = hashlib.sha1(json.dumps([versions, layout], sort_keys=True).encode()).hexdigest()
    return Snapshot(
        locations=locations, samples=samples, facilities=facilities, matrices=matrices,
        source_groups=source_groups, departements=departements, thresholds=thresholds,
        champion=champion, index=FacilityIndex.build(facility_table), features=features,
        facility_table=facility_table, versions=versions, etag=etag,
        arrow={"locations": _encode(locations), "samples": _encode(samples), "facilities": _encode(facilities),
               "split": _encode(split.to_frame())},
    )


class SnapshotStore:
    """Holds the current Snapshot: built at start, rebuilt when a table version or the champion changed."""

    def __init__(self, repos: Repos, geo_dir: Path | str, champion_loader: Callable[[], Champion],
                 champion_version: Callable[[], str], poll_seconds: float = 60):
        self._repos, self._geo_dir = repos, geo_dir
        self._loader, self._champion_version, self._poll = champion_loader, champion_version, poll_seconds
        self.current: Snapshot | None = None

    @classmethod
    def from_settings(cls) -> SnapshotStore:
        from mlflow import MlflowClient

        from pfas_trace.config import settings
        from pfas_trace.storage.factory import get_storage

        name, alias = settings.MLFLOW_MODEL_NAME, settings.MLFLOW_MODEL_ALIAS
        return cls(
            Repos(get_storage(), PredictionRepository.from_settings()), settings.GEO_DIR,
            lambda: Champion.load(name, alias),
            lambda: str(MlflowClient().get_model_version_by_alias(name, alias).version),
            settings.SNAPSHOT_POLL_SECONDS)

    def _stale(self) -> bool:
        return self.current is None or self.current.versions != {**self._repos.versions(), "model": self._champion_version()}

    async def check(self) -> None:
        """Rebuild when something changed; on failure keep the old snapshot and log."""
        try:
            if await asyncio.to_thread(self._stale):
                self.current = await asyncio.to_thread(build_snapshot, self._repos, self._geo_dir, self._loader)
        except Exception:
            log.exception("Snapshot rebuild failed, keeping the previous snapshot")

    async def start(self) -> None:
        await self.check()
        while True:
            await asyncio.sleep(self._poll)
            await self.check()
