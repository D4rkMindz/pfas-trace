"""Contract shared by every table storage backend (local parquet, BigQuery)."""
from abc import ABC, abstractmethod
from collections.abc import Sequence

import pandas as pd


class TableNotFound(LookupError):
    """The requested table does not exist in the storage backend."""


class MissingColumns(KeyError):
    """The table exists but lacks columns the caller asked for."""

    def __init__(self, table: str, missing: Sequence[str]):
        self.table = table
        self.missing = sorted(missing)
        super().__init__(f"Table {table!r} lacks the columns {self.missing}.")

    def __str__(self) -> str:
        # KeyError.__str__ wraps the message in quotes.
        return str(self.args[0])


class TableStorage(ABC):
    """Reads whole tables, or a subset of their columns, as DataFrames."""

    @abstractmethod
    def columns(self, table: str) -> list[str]:
        """Return the column names of `table` without reading its rows.

        Raises:
            TableNotFound: `table` does not exist.
        """

    @abstractmethod
    def read_table(
        self,
        table: str,
        columns: Sequence[str] | None = None,
        max_rows: int | None = None,
    ) -> pd.DataFrame:
        """Return the rows of `table`. Row order is not guaranteed.

        Args:
            table: Table name.
            columns: Columns to read; all columns when None.
            max_rows: Upper bound on returned rows (for quick samples); all rows when None.

        Raises:
            TableNotFound: `table` does not exist.
            MissingColumns: `table` lacks one of `columns`.
        """

    @abstractmethod
    def version(self, table: str) -> str:
        """Return a string that changes whenever `table` is rewritten.

        Raises:
            TableNotFound: `table` does not exist.
        """

    @abstractmethod
    def write_table(self, table: str, df: pd.DataFrame) -> None:
        """Replace `table` with `df`; readers never see a partial table."""

    def _check_columns(self, table: str, columns: Sequence[str] | None) -> None:
        if columns is None:
            return
        missing = set(columns) - set(self.columns(table))
        if missing:
            raise MissingColumns(table, list(missing))
