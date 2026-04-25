"""
cv_strategy.py — Walk-forward season-by-season cross-validation splits.

Each fold trains on all seasons before a given test season, ensuring no
future leakage.  The first fold requires at least `min_train_seasons`
complete seasons to be present before test evaluation begins.
"""

from __future__ import annotations

import pandas as pd


def playoff_season_cv_splits(
    df: pd.DataFrame,
    min_train_seasons: int = 10,
) -> list[tuple[list, list]]:
    """Return walk-forward CV splits over seasons.

    Each fold uses all seasons strictly before `test_season` as training
    data and one season as the test set.  Fold generation begins once
    at least `min_train_seasons` complete seasons are available.

    Parameters
    ----------
    df:
        DataFrame with a ``season`` column.
    min_train_seasons:
        Minimum number of seasons that must be in the training set before
        the first test fold is generated.

    Returns
    -------
    list of (train_idx, test_idx) pairs where each element contains index
    *values* (not integer positions).
    """
    seasons = sorted(df["season"].unique())
    splits: list[tuple[list, list]] = []

    for i, test_season in enumerate(seasons):
        train_seasons = seasons[:i]
        if len(train_seasons) < min_train_seasons:
            continue
        train_idx = df.index[df["season"].isin(train_seasons)].tolist()
        test_idx = df.index[df["season"] == test_season].tolist()
        if len(test_idx) == 0:
            continue
        splits.append((train_idx, test_idx))

    return splits


def fold_weights(splits: list[tuple], df: pd.DataFrame) -> list[float]:
    """Weight each fold by its training set size.

    Larger training sets produce more reliable models, so folds with
    more training data receive proportionally higher weight.  Weights
    are normalised to sum to 1.

    Parameters
    ----------
    splits:
        Output of :func:`playoff_season_cv_splits`.
    df:
        The same DataFrame used to generate ``splits``.

    Returns
    -------
    list of float weights aligned with ``splits``, summing to 1.0.
    """
    raw = [float(len(train_idx)) for train_idx, _ in splits]
    total = sum(raw)
    if total == 0:
        return [1.0 / len(splits)] * len(splits)
    return [w / total for w in raw]
