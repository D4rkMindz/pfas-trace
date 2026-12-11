"""BigQuery dataset as table storage, e.g. the 26H.DENG warehouse `pfas_import`.

Authentication uses Application Default Credentials
(`gcloud auth application-default login`), so no key file lives in the project.

A full table read costs about 500 MB of transfer for the feature table, so with a
`cache_dir` the adapter keeps one parquet copy per table. The cache file name carries
the table's last-modified time: when 26H.DENG republishes the table, the next read
downloads it again and deletes the stale copy.
"""
import logging
from collections.abc import Sequence

import pandas as pd
from google.api_core.exceptions import NotFound
from google.cloud import bigquery
from upath import UPath

from pfas_trace.config import relative_path
from pfas_trace.storage.base import TableNotFound, TableStorage

logger = logging.getLogger(__name__)


class BigQueryStorage(TableStorage):
    """Reads tables from one BigQuery dataset."""

    def __init__(
        self,
        project: str,
        dataset: str,
        cache_dir: UPath | None = None,
        client: bigquery.Client | None = None,
    ):
        self._project = project
        self._dataset = dataset
        self._cache_dir = cache_dir
        self._client = client

    @property
    def client(self) -> bigquery.Client:
        # Created on first use: building a client already resolves credentials.
        if self._client is None:
            self._client = bigquery.Client(project=self._project)
        return self._client

    def table_id(self, table: str) -> str:
        return f"{self._project}.{self._dataset}.{table}"

    def _get_table(self, table: str) -> bigquery.Table:
        try:
            return self.client.get_table(self.table_id(table))
        except NotFound as error:
            raise TableNotFound(
                f"BigQuery table {self.table_id(table)} does not exist. 26H.DENG publishes it "
                "with `pfas_import load` (TARGET=cloud)."
            ) from error

    def columns(self, table: str) -> list[str]:
        return [field.name for field in self._get_table(table).schema]

    def version(self, table: str) -> str:
        return str(int(self._get_table(table).modified.timestamp() * 1000))

    def write_table(self, table: str, df: pd.DataFrame) -> None:
        config = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
        self.client.load_table_from_dataframe(df, self.table_id(table), job_config=config).result()

    def read_table(
        self,
        table: str,
        columns: Sequence[str] | None = None,
        max_rows: int | None = None,
    ) -> pd.DataFrame:
        bq_table = self._get_table(table)
        self._check_columns(table, columns)
        selected = list(columns) if columns else None

        cache_path = self._cache_path(bq_table)
        if cache_path is not None and cache_path.exists():
            logger.info("Reading %s from cache %s", bq_table.full_table_id, relative_path(cache_path))
            with cache_path.open("rb") as file:
                df = pd.read_parquet(file, columns=selected)
            return df if max_rows is None else df.head(max_rows)

        # Partial reads skip the cache: it must always hold the complete table.
        if cache_path is not None and selected is None and max_rows is None:
            df = self._download(bq_table)
            self._write_cache(bq_table, cache_path, df)
            return df

        return self._download(bq_table, selected, max_rows)

    def _download(
        self,
        bq_table: bigquery.Table,
        columns: list[str] | None = None,
        max_rows: int | None = None,
    ) -> pd.DataFrame:
        fields = bq_table.schema
        if columns is not None:
            by_name = {field.name: field for field in fields}
            fields = [by_name[name] for name in columns]

        logger.info(
            "Downloading %s (%s rows, %s columns) from BigQuery",
            bq_table.full_table_id,
            bq_table.num_rows if max_rows is None else f"<= {max_rows}",
            len(fields),
        )
        rows = self.client.list_rows(bq_table, selected_fields=fields, max_results=max_rows)
        # The BigQuery Storage API reads full tables much faster than the REST API.
        return rows.to_dataframe(create_bqstorage_client=True)

    def _cache_path(self, bq_table: bigquery.Table) -> UPath | None:
        if self._cache_dir is None or bq_table.modified is None:
            return None
        version = int(bq_table.modified.timestamp() * 1000)
        return self._cache_dir / f"{self._cache_prefix(bq_table)}{version}.parquet"

    def _cache_prefix(self, bq_table: bigquery.Table) -> str:
        return f"{bq_table.project}.{bq_table.dataset_id}.{bq_table.table_id}."

    def _write_cache(self, bq_table: bigquery.Table, cache_path: UPath, df: pd.DataFrame) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        for stale in cache_path.parent.glob(f"{self._cache_prefix(bq_table)}*.parquet"):
            logger.info("Removing stale cache %s", relative_path(stale))
            stale.unlink()

        # Write to a temporary name first so an interrupted write never looks like a cache hit.
        partial = cache_path.with_suffix(".partial")
        with partial.open("wb") as file:
            df.to_parquet(file, index=False)
        partial.rename(cache_path)
        logger.info("Cached %s rows at %s", len(df), relative_path(cache_path))
