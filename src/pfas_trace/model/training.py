"""Shared training loop for the CNN and transformer models, with complete MLflow logging.

One call of `fit_and_log` is one MLflow run:

- per epoch (step = epoch): train/val loss and its terms, val RMSE/MAE/R² (overall and per
  sample matrix), AUC/F1 of hurdle models, learning rate, gradient norm, epoch/train/eval time,
  throughput and cumulative time
- per run: parameters, parameter count, timings, best epoch, test metrics under the same keys
  as 01_Baseline.ipynb (`rmse`, `mae`, `r2`) plus per-matrix test RMSE
- system metrics (CPU, RAM, GPU) sampled by MLflow during the run
- artifacts: epoch history and test predictions (for custom presentation graphs), diagnostic
  plots, preprocessing objects, the datasets and the PyTorch model with signature

A per-chemical model (`Split.y_chemicals`) also logs the RMSE over each sample's own panel (`own_panel_rmse`), its
green label (a `GreenDecision` fit on the validation outputs of the first stage, `decision/green.joblib`) with the
label metrics of `chemicals.label_metrics`, and `evaluation/test_per_chemical.csv`.

All metrics are on the `log1p(pfas_sum)` scale, like the baseline.
"""
import copy
import logging
import math
import re
import subprocess
import tempfile
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.data
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from mlflow.models import infer_signature
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error

from pfas_trace.model.chemicals import GreenDecision, chemical_metrics, label_metrics, panel_sum
from pfas_trace.model.cnn import RegressionCNN
from pfas_trace.repository.features import LOCATION_COLUMN, TARGET_COLUMN

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parents[1]

# Chart colours (validated categorical slots 1 and 2, blue sequential ramp for densities)
_SURFACE = "#fcfcfb"
_TEXT = "#0b0b0b"
_TEXT_SECONDARY = "#52514e"
_MUTED = "#898781"
_BLUE = "#2a78d6"
_ORANGE = "#eb6834"
_BLUE_RAMP = LinearSegmentedColormap.from_list(
    "pfas_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


@dataclass
class TrainConfig:
    max_epochs: int = 50
    patience: int = 5
    # Early stopping may fire only from this epoch on, e.g. after the noisy high-learning-rate part of OneCycle.
    min_epochs: int = 0
    batch_size: int = 512
    eval_batch_size: int = 8192
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    optimizer: Literal["adam", "adamw"] = "adam"
    scheduler: Literal["none", "onecycle"] = "none"
    grad_clip_norm: float | None = None
    # After early stopping, retrain from the initial weights on fit + val for best_epoch epochs, with a learning-rate
    # schedule over those epochs; only that model is evaluated on test, logged and returned.
    refit_on_val: bool = False
    seed: int = 42


@dataclass
class Split:
    """Model-ready arrays of one split. `frame` holds the source rows for logging; a per-chemical model also gets
    the per-chemical targets of `chemicals.chemical_targets` (`y_chemicals`)."""
    X: np.ndarray
    y: np.ndarray
    matrix: np.ndarray
    frame: pd.DataFrame
    weight: np.ndarray | None = None
    y_chemicals: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.y)

    def targets(self) -> np.ndarray:
        """The training target: log1p(pfas_sum), followed by the per-chemical targets if there are any."""
        if self.y_chemicals is None:
            return self.y
        return np.column_stack([self.y, self.y_chemicals]).astype(np.float32)


@dataclass
class TrainResult:
    run_id: str
    metrics: dict[str, float]
    history: pd.DataFrame
    predictions: pd.DataFrame
    model: RegressionCNN = field(repr=False)


@dataclass
class _Evaluation:
    outputs: dict[str, np.ndarray]
    terms: dict[str, float]
    seconds: float


def pick_device() -> torch.device:
    """CUDA if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed numpy and torch; call before building the model so its init is reproducible."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def metric_key(name: str) -> str:
    """'Surface water' -> 'surface_water' (MLflow-friendly and easy to filter)."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_").lower()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def nonzero_metrics(y_true: np.ndarray, p_nonzero: np.ndarray) -> dict[str, float]:
    """Quality of the hurdle head that decides whether PFAS was detected at all."""
    is_nonzero = y_true > 0
    metrics = {"f1": float(f1_score(is_nonzero, p_nonzero >= 0.5, zero_division=0))}
    if 0 < is_nonzero.sum() < len(is_nonzero):
        metrics["auc"] = float(roc_auc_score(is_nonzero, p_nonzero))
    return metrics


def per_matrix_metrics(y_true: np.ndarray, y_pred: np.ndarray, matrix: np.ndarray) -> pd.DataFrame:
    rows = []
    for name in sorted(pd.unique(matrix)):
        mask = matrix == name
        rows.append({
            "matrix": name,
            "rows": int(mask.sum()),
            "rmse": float(root_mean_squared_error(y_true[mask], y_pred[mask])),
            "mae": float(mean_absolute_error(y_true[mask], y_pred[mask])),
        })
    return pd.DataFrame(rows)


def _sync(device: torch.device) -> None:
    """Wait for queued GPU work so wall-clock timings are real."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PACKAGE_DIR, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None


@torch.no_grad()
def _evaluate(model: RegressionCNN, X: torch.Tensor, y: torch.Tensor, batch_size: int) -> _Evaluation:
    """Unweighted loss terms and all model outputs, batch by batch."""
    model.eval()
    device = X.device
    _sync(device)
    start = time.perf_counter()

    outputs: dict[str, list[torch.Tensor]] = {}
    term_sums: dict[str, torch.Tensor] = {}
    for begin in range(0, len(X), batch_size):
        xb, yb = X[begin:begin + batch_size], y[begin:begin + batch_size]
        out = model.outputs(xb)
        for key, value in model.loss_terms(out, yb).items():
            term_sums[key] = term_sums.get(key, 0.0) + value * len(xb)
        for key, value in out.items():
            outputs.setdefault(key, []).append(value.float().cpu())

    _sync(device)
    seconds = time.perf_counter() - start
    return _Evaluation(
        outputs={key: torch.cat(parts).numpy() for key, parts in outputs.items()},
        terms={key: float(total) / len(X) for key, total in term_sums.items()},
        seconds=seconds,
    )


def _split_metrics(evaluation: _Evaluation, split: Split, prefix: str) -> dict[str, float]:
    prediction = evaluation.outputs["prediction"]
    metrics = {f"{prefix}{key}": value for key, value in evaluation.terms.items()}
    metrics.update({f"{prefix}{key}": value for key, value in regression_metrics(split.y, prediction).items()})
    if "p_nonzero" in evaluation.outputs:
        metrics.update({
            f"{prefix}{key}": value
            for key, value in nonzero_metrics(split.y, evaluation.outputs["p_nonzero"]).items()
        })
    for row in per_matrix_metrics(split.y, prediction, split.matrix).itertuples():
        metrics[f"{prefix}rmse_{metric_key(row.matrix)}"] = row.rmse
    if split.y_chemicals is not None and "p_chemical" in evaluation.outputs:
        own = own_panel_sum(evaluation.outputs, split.y_chemicals)
        known = ~np.isnan(own)
        metrics[f"{prefix}own_panel_rmse"] = float(root_mean_squared_error(split.y[known], own[known]))
    return metrics


def own_panel_sum(outputs: Mapping[str, np.ndarray], y_chemicals: np.ndarray) -> np.ndarray:
    """The sum over each sample's own panel (the chemicals its lab analysed); NaN where the panel is unknown."""
    analysed = ~np.isnan(y_chemicals)
    own, _ = panel_sum(outputs["p_chemical"], outputs["level_chemical"], analysed)
    return np.where(analysed.any(axis=1), own, np.nan)


def fit_green_decision(outputs: Mapping[str, np.ndarray], val: Split, matrices: Sequence[str]) -> GreenDecision:
    """The green label of a per-chemical model, fit on its outputs for the validation rows (folds by station)."""
    return GreenDecision(matrices).fit(
        outputs, val.matrix, val.frame["year"].to_numpy(dtype=float), val.y > 0, val.frame[LOCATION_COLUMN].to_numpy()
    )


def chemical_evaluation(
    outputs: Mapping[str, np.ndarray], test: Split, decision: GreenDecision, chemicals: Sequence[str]
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """The test results of a per-chemical model beyond the served sum: the label metrics and `own_panel_rmse`, the
    columns it adds to the test predictions (`y_pred_own`, `p_present`, `present`) and the per-chemical table."""
    score = decision.score(outputs, test.matrix, test.frame["year"].to_numpy(dtype=float))
    own = own_panel_sum(outputs, test.y_chemicals)
    known = ~np.isnan(own)
    metrics = {
        **label_metrics(score, test.y > 0, decision.threshold, decision.both_80),
        "own_panel_rmse": float(root_mean_squared_error(test.y[known], own[known])),
    }
    columns = pd.DataFrame({"y_pred_own": own, "p_present": score, "present": score >= decision.threshold})
    return metrics, columns, chemical_metrics(outputs, test.y_chemicals, chemicals)


def log_chemical_artifacts(decision: GreenDecision, table: pd.DataFrame) -> None:
    """Log the green decision (`decision/green.joblib`, which `Champion` loads) and the per-chemical table."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "green.joblib"
        joblib.dump(decision, path)
        mlflow.log_artifact(str(path), artifact_path="decision")
    mlflow.log_text(table.to_csv(index=False), "evaluation/test_per_chemical.csv")


def _steps_per_epoch(n_rows: int, batch_size: int) -> int:
    # Batches of a single row are skipped: BatchNorm cannot train on them.
    return n_rows // batch_size + (1 if n_rows % batch_size >= 2 else 0)


def _make_optimizer(model: RegressionCNN, config: TrainConfig) -> torch.optim.Optimizer:
    if config.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)


def _make_scheduler(optimizer: torch.optim.Optimizer, config: TrainConfig, total_steps: int):
    if config.scheduler == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config.learning_rate, total_steps=total_steps)
    return None


def _train_epoch(
    model: RegressionCNN,
    X: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor | None,
    optimizer: torch.optim.Optimizer,
    scheduler,
    config: TrainConfig,
    generator: torch.Generator,
    max_grad_norm: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, int, int]:
    """One pass over the rows in random batches; returns (loss term sums, grad norm sum, rows seen, batches)."""
    model.train()
    term_sums: dict[str, torch.Tensor] = {}
    grad_norm_sum = torch.zeros((), device=X.device)
    n_seen = 0
    n_batches = 0
    order = torch.randperm(len(X), generator=generator).to(X.device)
    for begin in range(0, len(X), config.batch_size):
        index = order[begin:begin + config.batch_size]
        if len(index) < 2:
            continue
        out = model.outputs(X[index])
        terms = model.loss_terms(out, y[index], w[index] if w is not None else None)

        optimizer.zero_grad(set_to_none=True)
        terms["loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        for key, value in terms.items():
            term_sums[key] = term_sums.get(key, 0.0) + value.detach() * len(index)
        grad_norm_sum += grad_norm.detach()
        n_seen += len(index)
        n_batches += 1
    return term_sums, grad_norm_sum, n_seen, n_batches


def fit_and_log(
    model: RegressionCNN,
    fit: Split,
    val: Split,
    test: Split,
    config: TrainConfig,
    run_name: str,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    description: str | None = None,
    preprocessors: Mapping[str, Any] | None = None,
    input_columns: list[str] | None = None,
) -> TrainResult:
    """Train `model` with early stopping on validation RMSE and log everything to MLflow.

    Args:
        model: A `RegressionCNN`; its weights should already be initialised (see `seed_everything`).
        fit, val, test: Model-ready splits. `fit.weight` (optional) weights the training loss;
            validation and test metrics are always unweighted, like the baseline.
        config: Optimiser, schedule and stopping settings, logged as parameters.
        run_name: MLflow run name.
        params: Extra parameters to log, e.g. model hyperparameters and preprocessing choices.
        tags: MLflow tags, e.g. {"iteration": "2", "model": "OptimizedCNN"}.
        description: Run description shown in the MLflow UI.
        preprocessors: Fitted objects needed to rebuild the inputs, saved as joblib artifacts.
        input_columns: Names of the model input columns, logged with the scaler statistics.

    The summary metrics include `best_fit_rmse` and `fit_gap` (validation minus fit RMSE of the kept model).
    With `config.refit_on_val` the model is retrained on fit + val rows for `best_epoch` epochs after early
    stopping (not with sample weights), with its own learning-rate schedule over those epochs; epoch history and
    `best_*` metrics still describe the first stage.
    """
    if config.refit_on_val and fit.weight is not None:
        raise ValueError("refit_on_val does not support sample weights")
    device = pick_device()
    model = model.to(device)
    initial_state = copy.deepcopy(model.state_dict())
    generator = torch.Generator().manual_seed(config.seed)

    X_fit = torch.from_numpy(fit.X).to(device)
    y_fit = torch.from_numpy(fit.targets()).to(device)
    w_fit = torch.from_numpy(fit.weight).to(device) if fit.weight is not None else None
    X_val, y_val = torch.from_numpy(val.X).to(device), torch.from_numpy(val.targets()).to(device)
    X_test, y_test = torch.from_numpy(test.X).to(device), torch.from_numpy(test.targets()).to(device)

    steps_per_epoch = _steps_per_epoch(len(fit), config.batch_size)
    optimizer = _make_optimizer(model, config)
    scheduler = _make_scheduler(optimizer, config, config.max_epochs * steps_per_epoch)
    max_grad_norm = config.grad_clip_norm if config.grad_clip_norm is not None else math.inf
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    all_params = {
        **asdict(config),
        "model_class": type(model).__name__,
        "device": device.type,
        "torch_version": torch.__version__,
        "n_inputs": fit.X.shape[1],
        "n_fit_rows": len(fit),
        "n_val_rows": len(val),
        "n_test_rows": len(test),
        "steps_per_epoch": steps_per_epoch,
        "sample_weighting": fit.weight is not None,
        **(params or {}),
    }

    try:
        mlflow.set_system_metrics_sampling_interval(5)
    except Exception:  # older MLflow versions sample every 10 s
        pass

    with mlflow.start_run(run_name=run_name, description=description, log_system_metrics=True) as run:
        # `tags` may override the family, e.g. {"model_family": "transformer"}.
        mlflow.set_tags({"model_family": "cnn", **(tags or {})})
        if commit := _git_commit():
            mlflow.set_tag("git_commit", commit)
        mlflow.log_params(all_params)
        mlflow.log_metric("n_parameters", n_parameters)
        _log_datasets(fit, val, test)
        _log_preprocessors(preprocessors or {}, input_columns)

        history: list[dict[str, float]] = []
        best_val_rmse = math.inf
        best_epoch = 0
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
        run_start = time.perf_counter()

        for epoch in range(1, config.max_epochs + 1):
            _sync(device)
            epoch_start = time.perf_counter()
            term_sums, grad_norm_sum, n_seen, n_batches = _train_epoch(
                model, X_fit, y_fit, w_fit, optimizer, scheduler, config, generator, max_grad_norm,
            )
            _sync(device)
            train_seconds = time.perf_counter() - epoch_start

            val_eval = _evaluate(model, X_val, y_val, config.eval_batch_size)
            epoch_seconds = time.perf_counter() - epoch_start

            metrics = {f"train_{key}": float(total) / n_seen for key, total in term_sums.items()}
            metrics.update(_split_metrics(val_eval, val, prefix="val_"))
            metrics.update({
                "train_grad_norm": float(grad_norm_sum) / max(n_batches, 1),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_time_s": epoch_seconds,
                "epoch_train_time_s": train_seconds,
                "epoch_eval_time_s": val_eval.seconds,
                "train_samples_per_s": n_seen / train_seconds,
                "val_samples_per_s": len(val) / val_eval.seconds,
                "cumulative_time_s": time.perf_counter() - run_start,
            })

            if metrics["val_rmse"] < best_val_rmse:
                best_val_rmse = metrics["val_rmse"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            metrics["best_val_rmse"] = best_val_rmse

            mlflow.log_metrics(metrics, step=epoch)
            history.append({"epoch": epoch, **metrics})
            logger.info(
                "%s epoch %d/%d: train_loss=%.4f val_rmse=%.4f (%.1fs)",
                run_name, epoch, config.max_epochs, metrics["train_loss"], metrics["val_rmse"], epoch_seconds,
            )

            if epochs_without_improvement >= config.patience and epoch >= config.min_epochs:
                break

        total_train_seconds = time.perf_counter() - run_start
        model.load_state_dict(best_state)

        # The over-fitting check: validation minus fit RMSE of the kept model.
        best_fit_rmse = regression_metrics(
            fit.y, _evaluate(model, X_fit, y_fit, config.eval_batch_size).outputs["prediction"]
        )["rmse"]

        # The label learns from the validation outputs of this model, before a refit has seen the validation rows.
        decision = None
        if fit.y_chemicals is not None:
            best_val = _evaluate(model, X_val, y_val, config.eval_batch_size)
            decision = fit_green_decision(best_val.outputs, val, sorted(set(fit.matrix)))

        refit_metrics: dict[str, float] = {}
        if config.refit_on_val:
            model.load_state_dict(initial_state)
            X_all, y_all = torch.cat([X_fit, X_val]), torch.cat([y_fit, y_val])
            mlflow.log_param("n_refit_rows", len(X_all))
            optimizer = _make_optimizer(model, config)
            # Its own schedule over best_epoch epochs: it ends with the learning rate wound down, not at stage 1's
            # mid-schedule learning rate, where single epochs are noisy.
            scheduler = _make_scheduler(optimizer, config, best_epoch * _steps_per_epoch(len(X_all), config.batch_size))
            for epoch in range(1, best_epoch + 1):
                term_sums, _, n_seen, _ = _train_epoch(
                    model, X_all, y_all, None, optimizer, scheduler, config, generator, max_grad_norm,
                )
                refit_loss = float(term_sums["loss"]) / n_seen
                mlflow.log_metric("refit_train_loss", refit_loss, step=epoch)
                logger.info("%s refit epoch %d/%d: train_loss=%.4f", run_name, epoch, best_epoch, refit_loss)
            refit_metrics["refit_epochs"] = best_epoch

        test_eval = _evaluate(model, X_test, y_test, config.eval_batch_size)
        test_metrics = _split_metrics(test_eval, test, prefix="")
        # Same keys as the baseline runs: rmse, mae, r2 (+ auc, f1, rmse_<matrix>) on the test split.
        test_metrics = {key: value for key, value in test_metrics.items() if key not in test_eval.terms}
        test_metrics = {(f"test_{k}" if k.startswith("rmse_") else k): v for k, v in test_metrics.items()}
        chemical_columns = chemical_table = None
        if decision is not None:
            label, chemical_columns, chemical_table = chemical_evaluation(
                test_eval.outputs, test, decision, getattr(model, "chemicals", ())
            )
            test_metrics.update(label)
        summary = {
            **test_metrics,
            "best_epoch": best_epoch,
            "best_val_rmse": best_val_rmse,
            "best_fit_rmse": best_fit_rmse,
            "fit_gap": best_val_rmse - best_fit_rmse,
            **refit_metrics,
            "epochs_trained": len(history),
            "total_train_time_s": total_train_seconds,
            "mean_epoch_time_s": float(np.mean([h["epoch_time_s"] for h in history])),
            "test_inference_time_s": test_eval.seconds,
            "test_inference_rows_per_s": len(test) / test_eval.seconds,
        }
        mlflow.log_metrics(summary)
        mlflow.set_tag("stopped_early", str(len(history) < config.max_epochs).lower())

        history_df = pd.DataFrame(history)
        predictions = _predictions_frame(test, test_eval)
        if decision is not None:
            predictions = pd.concat([predictions, chemical_columns], axis=1)
            log_chemical_artifacts(decision, chemical_table)
        matrix_table = per_matrix_metrics(test.y, test_eval.outputs["prediction"], test.matrix)
        _log_tables(history_df, predictions, matrix_table)
        _log_figures(history_df, predictions, matrix_table, run_name)
        _log_model(model, test.X[:5], run_name)

    return TrainResult(
        run_id=run.info.run_id,
        metrics=summary,
        history=history_df,
        predictions=predictions,
        model=model,
    )


def _predictions_frame(test: Split, evaluation: _Evaluation) -> pd.DataFrame:
    keep = [c for c in ("name", "date", "lat", "lon", "matrix", TARGET_COLUMN) if c in test.frame.columns]
    frame = test.frame[keep].reset_index(drop=True).copy()
    frame["y_true"] = test.y
    frame["y_pred"] = evaluation.outputs["prediction"]
    frame["residual"] = frame["y_pred"] - frame["y_true"]
    for key in ("p_nonzero", "level"):
        if key in evaluation.outputs:
            frame[key] = evaluation.outputs[key]
    return frame


def _log_datasets(fit: Split, val: Split, test: Split) -> None:
    for context, split in (("training", fit), ("validation", val), ("test", test)):
        with warnings.catch_warnings():
            # The hint targets model signatures; this schema only describes the logged dataset.
            warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")
            dataset = mlflow.data.from_pandas(split.frame, name=f"pfas_features_{context}", targets=TARGET_COLUMN)
            mlflow.log_input(dataset, context=context)  # the schema is inferred lazily, here


def _log_preprocessors(preprocessors: Mapping[str, Any], input_columns: list[str] | None) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for name, obj in preprocessors.items():
            path = Path(tmp) / f"{name}.joblib"
            joblib.dump(obj, path)
            mlflow.log_artifact(str(path), artifact_path="preprocessing")

            scaler = getattr(obj, "named_steps", {}).get("scale")
            # A scaler fit on a DataFrame knows its columns (e.g. the context columns). Otherwise it covers
            # the leading input columns (the source grid; OptimizedCNN appends the matrix index).
            fitted_names = getattr(scaler, "feature_names_in_", None)
            names = list(fitted_names) if fitted_names is not None else input_columns
            if scaler is not None and names is not None and len(names) >= len(scaler.mean_):
                mlflow.log_dict({
                    column: {"mean": float(mean), "scale": float(scale)}
                    for column, mean, scale in zip(names, scaler.mean_, scaler.scale_)
                }, f"preprocessing/{name}_scaler.json")
            if hasattr(obj, "categories_"):
                mlflow.log_dict({"categories": list(obj.categories_)}, f"preprocessing/{name}.json")


def _log_tables(history: pd.DataFrame, predictions: pd.DataFrame, matrix_table: pd.DataFrame) -> None:
    mlflow.log_text(history.to_csv(index=False), "history/epochs.csv")
    mlflow.log_text(matrix_table.to_csv(index=False), "evaluation/test_per_matrix.csv")
    log_test_predictions(predictions)


def log_test_predictions(predictions: pd.DataFrame) -> None:
    """Log `evaluation/test_predictions.parquet` (keys, y_true, y_pred, residual), which `Champion` and the serving check read."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test_predictions.parquet"
        predictions.to_parquet(path, index=False)
        mlflow.log_artifact(str(path), artifact_path="evaluation")


def _style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(_SURFACE)
    ax.set_title(title, color=_TEXT, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=_TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=_TEXT_SECONDARY)
    ax.tick_params(colors=_MUTED)
    ax.grid(True, color="#e6e5e1", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)


def _figure(ncols: int = 1, width: float = 6.4) -> tuple[plt.Figure, list[plt.Axes]]:
    fig, axes = plt.subplots(1, ncols, figsize=(width, 4.2), facecolor=_SURFACE, squeeze=False)
    return fig, list(axes[0])


def _log_figures(history: pd.DataFrame, predictions: pd.DataFrame, matrix_table: pd.DataFrame, run_name: str) -> None:
    epochs = history["epoch"]

    # Learning curves: loss (small multiple 1) and validation RMSE (small multiple 2), one axis each.
    fig, (loss_ax, rmse_ax) = _figure(ncols=2, width=11)
    loss_ax.plot(epochs, history["train_loss"], color=_BLUE, linewidth=2, marker="o", markersize=4, label="train")
    loss_ax.plot(epochs, history["val_loss"], color=_ORANGE, linewidth=2, marker="o", markersize=4, label="validation")
    loss_ax.legend(frameon=False, labelcolor=_TEXT_SECONDARY)
    _style(loss_ax, "Loss per epoch", "epoch", "loss")
    rmse_ax.plot(epochs, history["val_rmse"], color=_ORANGE, linewidth=2, marker="o", markersize=4)
    best = history.loc[history["val_rmse"].idxmin()]
    rmse_ax.annotate(f"best {best['val_rmse']:.3f} @ epoch {int(best['epoch'])}", (best["epoch"], best["val_rmse"]),
                     textcoords="offset points", xytext=(6, 8), ha="left", color=_TEXT_SECONDARY, fontsize=9)
    _style(rmse_ax, "Validation RMSE (log1p)", "epoch", "RMSE")
    for ax in (loss_ax, rmse_ax):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(run_name, color=_TEXT, x=0.01, ha="left")
    fig.tight_layout()
    mlflow.log_figure(fig, "plots/learning_curves.png")
    plt.close(fig)

    # Timing: train and evaluation share of every epoch, stacked with a surface gap.
    fig, (ax,) = _figure()
    ax.bar(epochs, history["epoch_train_time_s"], color=_BLUE, edgecolor=_SURFACE, linewidth=2, label="train")
    ax.bar(epochs, history["epoch_eval_time_s"], bottom=history["epoch_train_time_s"], color=_ORANGE,
           edgecolor=_SURFACE, linewidth=2, label="validation")
    ax.legend(frameon=False, labelcolor=_TEXT_SECONDARY)
    _style(ax, f"Time per epoch · total {history['cumulative_time_s'].iloc[-1]:.0f}s", "epoch", "seconds")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    mlflow.log_figure(fig, "plots/epoch_timing.png")
    plt.close(fig)

    # Predicted vs measured density on the test split.
    fig, (ax,) = _figure(width=5.6)
    hb = ax.hexbin(predictions["y_true"], predictions["y_pred"], gridsize=60, bins="log", cmap=_BLUE_RAMP, mincnt=1)
    limit = float(max(predictions["y_true"].max(), predictions["y_pred"].max()))
    ax.plot([0, limit], [0, limit], color=_MUTED, linewidth=1, linestyle="--")
    fig.colorbar(hb, ax=ax, label="rows (log)")
    _style(ax, "Test: predicted vs measured", "measured log1p(pfas_sum)", "predicted log1p(pfas_sum)")
    fig.tight_layout()
    mlflow.log_figure(fig, "plots/pred_vs_actual.png")
    plt.close(fig)

    # Residual distribution.
    fig, (ax,) = _figure()
    ax.hist(predictions["residual"], bins=100, color=_BLUE, edgecolor=_SURFACE, linewidth=0.5)
    ax.axvline(0, color=_MUTED, linewidth=1, linestyle="--")
    ax.set_yscale("log")
    _style(ax, "Test residuals (predicted − measured)", "residual (log1p)", "rows (log)")
    fig.tight_layout()
    mlflow.log_figure(fig, "plots/residuals.png")
    plt.close(fig)

    # Test RMSE per sample matrix.
    table = matrix_table.sort_values("rmse")
    fig, (ax,) = _figure(width=7)
    ax.barh(table["matrix"], table["rmse"], color=_BLUE, edgecolor=_SURFACE, linewidth=2, height=0.7)
    for y, (rmse, rows) in enumerate(zip(table["rmse"], table["rows"])):
        ax.annotate(f"{rmse:.2f}  (n={rows:,})", (rmse, y), textcoords="offset points", xytext=(4, 0),
                    va="center", color=_TEXT_SECONDARY, fontsize=8)
    ax.set_xlim(0, table["rmse"].max() * 1.35)
    _style(ax, "Test RMSE per sample matrix", "RMSE (log1p)", "")
    ax.grid(False, axis="y")
    fig.tight_layout()
    mlflow.log_figure(fig, "plots/test_rmse_per_matrix.png")
    plt.close(fig)


def _log_model(model: RegressionCNN, example: np.ndarray, name: str) -> None:
    model = model.to("cpu").eval()
    with torch.no_grad():
        example_output = model(torch.from_numpy(example)).numpy()
    mlflow.pytorch.log_model(
        model,
        name=name,
        signature=infer_signature(example, example_output),
        input_example=example,
        # Bundle the package so the model loads without pfas_trace installed.
        code_paths=[str(PACKAGE_DIR)],
        # pickle keeps the full module (outputs(), p_nonzero, cls_attention); pt2 keeps forward() only.
        serialization_format="pickle",
    )
