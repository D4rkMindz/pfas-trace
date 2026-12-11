"""  Handles all static global variables (loaded vom .env and project-interns)
config.py = systemic Defaults + persistend values
.env = Enduser-overridable Settings + dynamische Runtime-Results

DATA_DIR is a local directory or an S3 prefix (e.g. s3://pfas-trace/data). The DATASET_* paths are
UPaths, so `.exists()`, `.open()`, `/` and `.glob()` work for both. pandas and pyarrow don't take a
remote UPath object: pass `str(path)` (fsspec/s3fs resolves s3://) or an open file handle.

    pd.read_parquet(str(DATASET_IMPORT))
    df.to_parquet(str(DATASET_FEATURES))
"""
import logging
import os
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlparse

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from upath import UPath

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# MLflow reads its credentials from the environment, not from these settings (see _export_mlflow_auth).
_MLFLOW_AUTH_VARIABLES = ("MLFLOW_TRACKING_TOKEN", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class Settings(BaseSettings):
    """ All settings that can be defined in .env or have a default value. """
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        # .env is shared with docker compose and the AWS/S3 clients (S3_*, AWS_*), so keys that
        # are not settings here are ignored instead of rejected.
        extra="ignore"
    )

    # LOGGING
    LOG_LEVEL: Literal["ERROR", "WARNING", "INFO", "DEBUG"] = 'INFO'
    LOG_FORMAT: str = "%(asctime)s :: %(name)s :: %(levelname)s :: %(message)s"

    # Where the datasets live: a local directory or an S3 prefix such as s3://pfas-trace/data.
    # S3 credentials and endpoint come from the environment (AWS_*, FSSPEC_S3_*); the JupyterHub
    # (note.darker.dev) sets them, and its PFAS-trace image sets DATA_DIR=s3://pfas-trace/data.
    DATA_DIR: str = str(PROJECT_ROOT / "data")

    # PFAS hub
    DATASET_URL: str = "https://pdh.cnrs.fr/download/full.parquet"

    # MLflow tracking server, one of:
    # - local docker-compose.yml stack: http://localhost:5050 (default), needs POSTGRES_MLFLOW_*
    # - ml.darker.dev: https://ml.darker.dev with MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD
    #   (or MLFLOW_TRACKING_TOKEN)
    # - JupyterHub (note.darker.dev): the hub sets MLFLOW_TRACKING_URI=http://note-mlflow:5000, a gateway
    #   that adds the credentials itself.
    # Environment variables override .env.
    MLFLOW_TRACKING_URI: str = "http://localhost:5050"
    # Experiment that collects every model run (baselines and CNNs) for side-by-side comparison
    MLFLOW_EXPERIMENT: str = "pfas-sum"
    MLFLOW_TRACKING_TOKEN: str | None = None
    MLFLOW_TRACKING_USERNAME: str | None = None
    MLFLOW_TRACKING_PASSWORD: str | None = None
    # Only used by docker-compose.yml (the local MLflow), declared here because .env is shared.
    # Required only when MLflow is that local stack; see _require_postgres_for_local_mlflow.
    POSTGRES_MLFLOW_USER: str | None = None
    POSTGRES_MLFLOW_PASSWORD: str | None = None
    POSTGRES_MLFLOW_DB: str | None = None

    # Feature storage backend read by pfas_trace.repository.features
    # parquet: DATA_DIR/features.parquet and DATA_DIR/facility_tokens.parquet (`make features`)
    # bigquery: tables published by the 26H.DENG pipeline
    FEATURE_STORAGE: Literal["parquet", "bigquery"] = "parquet"

    # Google Cloud Platform (auth: `gcloud auth application-default login`)
    GCLOUD_PROJECT: str = "pfas-trace"
    BIGQUERY_DATASET: str = "pfas_import"
    # Cache full BigQuery tables as parquet in DATA_DIR/bigquery, invalidated when the table changes
    BIGQUERY_CACHE: bool = True

    # BigQuery dataset of the pfas_predictions table (pfas_trace_dev in dev)
    PREDICTION_DATASET: str = "pfas_trace"
    # Registered MLflow model served by the API and the predictor
    MLFLOW_MODEL_NAME: str = "pfas-trace"
    # Model alias the API and the predictor follow
    MLFLOW_MODEL_ALIAS: str = "champion"
    # How often the API checks for a new data snapshot
    SNAPSHOT_POLL_SECONDS: int = 60
    # How often the predictor loop runs
    PREDICTOR_POLL_SECONDS: int = 600
    # Folder with departements.geojson and communes.json
    GEO_DIR: str = str(PROJECT_ROOT / "web" / "public" / "geo")

    # Google Cloud Storage

    # Agent Configuration

    @property
    def uses_local_mlflow(self) -> bool:
        """True when MLflow is the docker-compose.yml stack on this machine, without credentials."""
        has_credentials = self.MLFLOW_TRACKING_TOKEN or self.MLFLOW_TRACKING_PASSWORD
        return not has_credentials and urlparse(self.MLFLOW_TRACKING_URI).hostname in _LOCAL_HOSTS

    @model_validator(mode="after")
    def _require_postgres_for_local_mlflow(self) -> Self:
        if self.uses_local_mlflow:
            missing = [
                name
                for name in ("POSTGRES_MLFLOW_USER", "POSTGRES_MLFLOW_PASSWORD", "POSTGRES_MLFLOW_DB")
                if not getattr(self, name)
            ]
            if missing:
                raise ValueError(
                    f"MLFLOW_TRACKING_URI={self.MLFLOW_TRACKING_URI} is the local docker-compose.yml MLflow, "
                    f"which needs {', '.join(missing)} in .env. For ml.darker.dev set MLFLOW_TRACKING_URI and "
                    "MLFLOW_TRACKING_USERNAME/MLFLOW_TRACKING_PASSWORD (or MLFLOW_TRACKING_TOKEN) instead."
                )
        return self


def _export_mlflow_auth(settings: Settings) -> None:
    """Hand MLflow credentials from .env to MLflow, which only reads the process environment."""
    for name in _MLFLOW_AUTH_VARIABLES:
        value = getattr(settings, name)
        if value and name not in os.environ:
            os.environ[name] = value


settings = Settings()
_export_mlflow_auth(settings)

DATA_DIR = UPath(settings.DATA_DIR)
DATASET_IMPORT = DATA_DIR / "export.parquet"

# Both written by `make features` from the 26H.DENG import files (last_import.parquet, last_facility_tokens.parquet).
DATASET_FEATURES = DATA_DIR / "features.parquet"
DATASET_FACILITY_TOKENS = DATA_DIR / "facility_tokens.parquet"

DATASET_PRESUMPTIVE_USERS = DATA_DIR / "extract.presumptive-users.parquet"
DATASET_USERS = DATA_DIR / "extract.users.parquet"

DATASET_MEASUREMENTS = DATA_DIR / "extract.measurements.parquet"
DATASET_MEASUREMENTS_BY_CHEMICAL = DATA_DIR / "extract.pfas-measurements.parquet"
DATASET_MEASUREMENT_DISTANCES = DATA_DIR / "extract.pfas-measurement-distances.parquet"


def setup_logging():
    """ Configures the logger once at the beginning """
    logging.basicConfig(format=settings.LOG_FORMAT,
                        level=settings.LOG_LEVEL)


def relative_path(path: str | os.PathLike) -> Path | str | os.PathLike:
    """Return `path` relative to the repository, so outputs don't show the local checkout.

    Paths outside the repository (S3, a data folder elsewhere) come back unchanged.
    """
    try:
        return Path(path).relative_to(PROJECT_ROOT)
    except (TypeError, ValueError):
        return path
