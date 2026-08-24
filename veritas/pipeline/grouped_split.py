"""Grouped train/test split — keeps all rows for one group in the same fold.

Used when a dataset spec declares `group_column` (e.g. sow_id in the
farrowing case study). Datasets without a group_column fall back to a
plain sklearn train_test_split so existing callers are unaffected.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.model_selection import train_test_split

if TYPE_CHECKING:
    from symex.sr.dataset_spec import DatasetSpec


def grouped_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | list | None,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split X, y into train/test while keeping group members together.

    When `groups` is None or all-unique, falls back to a plain random split
    (same behaviour as sklearn train_test_split with the same seed).

    Parameters
    ----------
    X : array of shape (n, p)
    y : array of shape (n,)
    groups : 1-D array of group labels (e.g. sow IDs), or None
    test_size : fraction of *groups* (not rows) reserved for test
    seed : random seed for reproducibility

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    if groups is None:
        return train_test_split(X, y, test_size=test_size, random_state=seed)

    groups = np.asarray(groups)
    unique_groups = np.unique(groups)

    if len(unique_groups) == len(groups):
        # Every row is its own group — plain split.
        return train_test_split(X, y, test_size=test_size, random_state=seed)

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_groups)
    n_test_groups = max(1, round(len(shuffled) * test_size))
    test_groups = set(shuffled[:n_test_groups])

    test_mask = np.array([g in test_groups for g in groups])
    train_mask = ~test_mask

    return X[train_mask], X[test_mask], y[train_mask], y[test_mask]


def load_groups(spec: "DatasetSpec") -> "np.ndarray | None":
    """Return group labels for a CSV-backed spec's group_column, or None.

    Re-reads the CSV declared by ``spec.csv_path`` to pull out
    ``spec.group_column``, since :func:`symex.sr.fitter.load_dataset` drops
    it from the feature matrix. Returns None when the spec has no
    group_column (or no csv_path) — callers should treat that as "no
    grouping needed" and pass groups=None to :func:`grouped_train_test_split`.

    The returned array is filtered with the *same* row-validity mask that
    :func:`symex.sr.fitter.load_dataset` used to build X/y (via the shared
    :func:`symex.sr.fitter.csv_row_valid_mask` helper) — group_column is read
    from a separate, independent CSV read, so without applying the identical
    filter here, any row dropped by NaN-filtering on the feature/target side
    would leave the groups array longer than X/y, and
    :func:`grouped_train_test_split`'s boolean-mask indexing would raise an
    IndexError ("boolean index did not match indexed array").
    """
    group_col = spec.group_column
    if not group_col:
        return None
    csv_path = spec.csv_path
    if not csv_path:
        return None

    import pandas as pd
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Data file not found for dataset '{spec.name}': {csv_path}\n"
            "Place the CSV at the path declared in config/dataset_specs.yaml."
        )
    if group_col not in df.columns:
        raise ValueError(
            f"group_column '{group_col}' not found in {csv_path}. "
            f"Available columns: {list(df.columns)}"
        )

    groups = df[group_col].values
    from symex.sr.fitter import csv_row_valid_mask
    valid_mask = csv_row_valid_mask(spec)
    if valid_mask is not None:
        if len(valid_mask) != len(groups):
            raise ValueError(
                f"Row-count mismatch while aligning group labels for dataset "
                f"'{spec.name}': the CSV has {len(groups)} rows but the "
                f"row-validity mask computed {len(valid_mask)}. This should "
                "not happen — both are derived from the same CSV read."
            )
        groups = groups[valid_mask]
    return groups