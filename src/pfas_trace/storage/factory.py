"""Builds the storage backend selected by `FEATURE_STORAGE` in `.env`."""
from typing import Literal

from pfas_trace.config import DATA_DIR, DATASET_FACILITY_TOKENS, DATASET_FEATURES, settings
from pfas_trace.storage.base import TableStorage

StorageBackend = Literal["parquet", "bigquery"]

# Table name -> local file. Must match the table names the repositories ask for.
PARQUET_FILES = {
    "pfas_features": DATASET_FEATURES,
    "pfas_facility_tokens": DATASET_FACILITY_TOKENS,
    "pfas_facilities": DATA_DIR / "facilities.parquet",
    "pfas_substances": DATA_DIR / "substances.parquet",
    "pfas_predictions": DATA_DIR / "predictions.parquet",
    "pfas_substance_predictions": DATA_DIR / "substance_predictions.parquet",
}
BIGQUERY_CACHE_DIR = DATA_DIR / "bigquery"


def get_storage(backend: StorageBackend | None = None, dataset: str | None = None) -> TableStorage:
    """Return the storage for `backend`, or for `settings.FEATURE_STORAGE` when None.

    `dataset` overrides the BigQuery dataset (default `settings.BIGQUERY_DATASET`); parquet ignores it.
    """
    backend = backend or settings.FEATURE_STORAGE

    if backend == "parquet":
        from pfas_trace.storage.parquet import ParquetStorage

        return ParquetStorage(PARQUET_FILES)

    if backend == "bigquery":
        # Imported here so the parquet backend works without google-cloud packages loaded.
        from pfas_trace.storage.bigquery import BigQueryStorage

        return BigQueryStorage(
            project=settings.GCLOUD_PROJECT,
            dataset=dataset or settings.BIGQUERY_DATASET,
            cache_dir=BIGQUERY_CACHE_DIR if settings.BIGQUERY_CACHE else None,
        )

    raise ValueError(f"Unknown storage backend {backend!r}; use 'parquet' or 'bigquery'.")
