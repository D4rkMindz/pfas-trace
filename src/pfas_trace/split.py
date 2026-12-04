"""Train/test splits that keep every sampling location on one side.

Measurements from the same location repeat over time, so a random row split leaks a
location's level into the test set. Grouping by location measures how well the model
explains PFAS levels at places it has never seen, which is what the research question asks.
"""
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


@dataclass(frozen=True)
class TrainTestSplit:
    train: pd.DataFrame
    test: pd.DataFrame


def split_by_group(
    df: pd.DataFrame,
    group_column: str = "name",
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainTestSplit:
    """Split `df` so that no value of `group_column` appears in both train and test.

    The defaults match notebooks/training/01_Baseline.ipynb. GroupShuffleSplit draws
    from the sorted unique groups, so the split does not depend on row order.
    """
    if group_column not in df.columns:
        raise KeyError(f"Cannot split by {group_column!r}: the column does not exist.")
    if df[group_column].isna().any():
        raise ValueError(
            f"Cannot split by {group_column!r}: {df[group_column].isna().sum()} rows have no "
            "group, and GroupShuffleSplit would assign them as one shared group."
        )

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df[group_column]))

    return TrainTestSplit(
        train=df.iloc[train_idx].reset_index(drop=True),
        test=df.iloc[test_idx].reset_index(drop=True),
    )
