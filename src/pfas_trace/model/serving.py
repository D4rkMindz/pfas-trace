"""Serving: load the champion model and rebuild its inputs from feature rows, for every model family.

The training notebooks build inputs in notebook code; `Champion.build_inputs` repeats those recipes
(same column order) per family, detected from the preprocessing artifacts of the model's run.

A per-chemical champion also serves its green label (`decision/green.joblib` of its run) and each chemical
(`chemical_predictions`).
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import mlflow
import mlflow.artifacts
import mlflow.pytorch
import mlflow.sklearn
import numpy as np
import pandas as pd
import torch
from mlflow import MlflowClient
from mlflow.models import Model

from pfas_trace.model import analysis, preprocessing

MIN_MATRIX_ROWS = 50  # fewer test rows than this: the interval uses the residuals of all matrices
BATCH_SIZE = 8192

_FAMILIES = {
    frozenset(): "sklearn",
    frozenset({"features"}): "simple_cnn",
    frozenset({"features", "context"}): "simple_cnn",
    frozenset({"source_grid", "matrix_encoder"}): "source_grid",
    frozenset({"source_grid", "matrix_encoder", "context"}): "source_grid_context",
    frozenset({"facility_tokens", "matrix_encoder", "context"}): "facility_tokens",
}


class UnsupportedChampion(Exception):
    """The champion's inputs cannot be rebuilt from feature rows."""


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Same semantics as `FeatureRepository.feature_columns`, for a frame of pfas_features rows."""
    return [c for c in frame.columns if c.endswith(tuple(f"_{s}" for s in preprocessing.SOURCE_FEATURE_SUFFIXES))]


@dataclass
class Champion:
    name: str | None
    alias: str | None
    version: str | None
    run_id: str
    run_name: str
    family: str
    model: object = field(repr=False)
    preprocessors: dict[str, object] = field(repr=False)
    residuals: pd.DataFrame = field(repr=False)  # columns: matrix, residual
    uri: str = ""  # models:/name/version, or models:/<logged model id> for a run that is not registered
    input_names: list[str] = field(default_factory=list, repr=False)  # sklearn: its signature's columns, read once
    decision: object | None = field(default=None, repr=False)  # the GreenDecision of a per-chemical model

    @classmethod
    def load(cls, name: str, alias: str, client: MlflowClient | None = None) -> Champion:
        client = client or MlflowClient()
        mv = client.get_model_version_by_alias(name, alias)
        return cls._load(client, mv.run_id, f"models:/{name}/{mv.version}", name, alias, str(mv.version))

    @classmethod
    def from_run(cls, run_id: str, client: MlflowClient | None = None) -> Champion:
        """Load the model logged by `run_id`, registered or not (no name, alias or version)."""
        client = client or MlflowClient()
        # Not runs:/<id>/model: MLflow 3 keeps models outside the run's artifacts, the server answers that path with
        # a 500 and the client retries for minutes before falling back. The last logged model is the explicit one.
        model_id = client.get_run(run_id).outputs.model_outputs[-1].model_id
        return cls._load(client, run_id, f"models:/{model_id}", None, None, None)

    @classmethod
    def _load(cls, client: MlflowClient, run_id: str, uri: str, name, alias, version) -> Champion:
        run = client.get_run(run_id)

        preprocessors: dict[str, object] = {}
        with tempfile.TemporaryDirectory() as tmp:
            for info in client.list_artifacts(run_id, "preprocessing"):
                if info.path.endswith(".joblib"):
                    local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=info.path, dst_path=tmp)
                    preprocessors[Path(info.path).stem] = joblib.load(local)
            local = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="evaluation/test_predictions.parquet", dst_path=tmp)
            predictions = pd.read_parquet(local)
            decision = None
            if any(info.path == "decision/green.joblib" for info in client.list_artifacts(run_id, "decision")):
                decision = joblib.load(mlflow.artifacts.download_artifacts(
                    run_id=run_id, artifact_path="decision/green.joblib", dst_path=tmp))
        residuals = predictions[["matrix", "residual"]].astype({"matrix": str})

        family = _FAMILIES.get(frozenset(preprocessors))
        if family is None:
            raise UnsupportedChampion(f"Unknown preprocessors {sorted(preprocessors)}")

        flavors = Model.load(uri).flavors
        if "pytorch" in flavors:
            model = mlflow.pytorch.load_model(uri, map_location="cpu")
        else:
            model = mlflow.sklearn.load_model(uri)
        champion = cls(name, alias, version, run_id, run.info.run_name, family, model, preprocessors, residuals, uri,
                       decision=decision)
        if family == "sklearn":
            champion.input_names = champion._input_names()
        return champion

    def _input_names(self) -> list[str]:
        signature = Model.load(self.uri).signature
        if signature is None:
            raise UnsupportedChampion("model logged without a signature: its input columns are unknown")
        return [i.name for i in signature.inputs.inputs]

    def _context(self, frame: pd.DataFrame) -> np.ndarray:
        """Context columns the preprocessor was fitted on (champions before V5: `year` only)."""
        context = self.preprocessors["context"]
        return context.transform(frame[list(context.feature_names_in_)])

    def build_inputs(self, frame: pd.DataFrame, tokens: pd.DataFrame) -> np.ndarray | pd.DataFrame:
        """Model inputs of `frame` in the column order of the training notebook of this family (float32, sklearn: columns)."""
        p = self.preprocessors
        if self.family == "sklearn":
            # A DataFrame, not float32: HistGradientBoosting encodes a `matrix` input itself, by value.
            return frame[self.input_names]
        if self.family == "simple_cnn":
            parts = [p["features"].transform(frame[feature_columns(frame)])]
            if "context" in p:
                parts.append(self._context(frame))
            return np.column_stack(parts).astype(np.float32)

        _, grid = preprocessing.source_grid_columns(feature_columns(frame))
        if self.family == "facility_tokens":
            parts = [p["facility_tokens"].transform(frame["location_id"], tokens)]
        else:
            parts = [p["source_grid"].transform(frame[grid])]
        parts.append(p["matrix_encoder"].transform(frame["matrix"]))
        if "context" in p:
            parts.append(self._context(frame))
        return np.column_stack(parts).astype(np.float32)

    def outputs(self, frame: pd.DataFrame, tokens: pd.DataFrame) -> dict[str, np.ndarray]:
        """The model's outputs for the rows of `frame`: at least `prediction`; a per-chemical model adds its chemicals."""
        X = self.build_inputs(frame, tokens)
        if self.family == "sklearn":
            if hasattr(self.model, "outputs"):  # PerChemicalHGB
                return self.model.outputs(X)
            return {"prediction": np.asarray(self.model.predict(X), dtype=np.float64)}
        if hasattr(self.model, "outputs"):
            return analysis.model_outputs(self.model, X, BATCH_SIZE)
        # shortcut: MLflow logs torch models as torch.export graphs by default (forward only, no p_nonzero or
        # attention); log them with serialization_format="pickle" in training._log_model to get both.
        with torch.no_grad():
            parts = [self.model(torch.from_numpy(X[i:i + BATCH_SIZE])).numpy() for i in range(0, len(X), BATCH_SIZE)]
        return {"prediction": np.concatenate(parts)}

    def predict(
        self, frame: pd.DataFrame, tokens: pd.DataFrame, outputs: dict[str, np.ndarray] | None = None
    ) -> pd.DataFrame:
        """Per row of `frame`: the prediction (log1p), its value with an interval, `p_nonzero`, and with a green
        decision `p_present` and `present`. `outputs` (of `outputs`) saves computing them again."""
        outputs = self.outputs(frame, tokens) if outputs is None else outputs
        prediction = outputs["prediction"]

        low_q, high_q = self._quantiles(frame["matrix"].astype(str).to_numpy())
        out = pd.DataFrame({
            "prediction": prediction,
            "value": np.expm1(prediction).clip(min=0),
            "low": np.expm1(prediction - high_q).clip(min=0),
            "high": np.expm1(prediction - low_q).clip(min=0),
            "p_nonzero": outputs.get("p_nonzero", np.full(len(frame), np.nan)),
        }, index=frame.index)
        # api/app.py reads attention as shares of the facility slots; a source transformer attends over source groups.
        if self.family == "facility_tokens" and "cls_attention" in outputs:
            out["attention"] = list(outputs["cls_attention"].astype(float).tolist())
        if self.decision is not None:
            score = self.decision.score(
                outputs, frame["matrix"].astype(str).to_numpy(), frame["year"].to_numpy(dtype=float))
            out["p_present"] = score
            out["present"] = score >= self.decision.threshold
        return out

    def chemical_predictions(self, outputs: dict[str, np.ndarray]) -> pd.DataFrame | None:
        """One row per scored row (`row`, its position) and chemical (`substance`): `p_detected` (if a lab analyses
        it), `p_analysed` (that a lab there does) and `value` (if detected). None for a model of the sum."""
        if "p_chemical" not in outputs:
            return None
        n_rows, n_chemicals = outputs["p_chemical"].shape
        return pd.DataFrame({
            "row": np.repeat(np.arange(n_rows), n_chemicals),
            "substance": pd.Categorical.from_codes(np.tile(np.arange(n_chemicals), n_rows), list(self.model.chemicals)),
            "p_detected": outputs["p_chemical"].astype(np.float32).ravel(),
            "p_analysed": outputs["panel_chemical"].astype(np.float32).ravel(),
            "value": np.expm1(outputs["level_chemical"].clip(min=0)).astype(np.float32).ravel(),
        })

    def _quantiles(self, matrices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(q10, q90) of the test residuals per row; the matrix's own residuals when it has enough rows."""
        everything = np.quantile(self.residuals["residual"], [0.1, 0.9])
        per_matrix = {}
        for matrix, group in self.residuals.groupby("matrix")["residual"]:
            if len(group) >= MIN_MATRIX_ROWS:
                per_matrix[matrix] = np.quantile(group, [0.1, 0.9])
        q = np.array([per_matrix.get(m, everything) for m in matrices]).reshape(-1, 2)
        return q[:, 0], q[:, 1]
