"""Grouped train/test split — keeps all rows for one group in the same fold.

Used when a dataset spec declares `group_column` (e.g. sow_id in the
farrowing case study). Datasets without a group_column fall back to a
plain sklearn train_test_split so existing callers are unaffected.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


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