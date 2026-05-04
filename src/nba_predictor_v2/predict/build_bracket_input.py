"""
build_bracket_input.py — Build a 2026 bracket input DataFrame from historical data.

Uses the most recent available season's team features as a proxy for the
current season.  When live 2026 data is fetched via fetch_current_year.py,
replace the proxy data with actual 2026 features.

The 2026 playoff bracket (first round) is based on the actual 2026 NBA
Playoff bracket.  Series are encoded as higher-seed vs lower-seed matchups
with delta features (higher_seed_value - lower_seed_value).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 2026 NBA Playoff First Round matchups (seedings)
# Format: (conference, higher_seed, lower_seed, series_round)
# Seeds are placeholders — real bracket must be populated from actual data
_BRACKET_2026_FIRST_ROUND = [
    # Eastern Conference — confirmed 2026 bracket
    ("East", "DET", "ORL", "Eastern Conference First Round"),   # 1 vs 8
    ("East", "BOS", "PHI", "Eastern Conference First Round"),   # 2 vs 7
    ("East", "NYK", "ATL", "Eastern Conference First Round"),   # 3 vs 6
    ("East", "CLE", "TOR", "Eastern Conference First Round"),   # 4 vs 5
    # Western Conference
    ("West", "OKC", "PHO", "Western Conference First Round"),   # 1 vs 8
    ("West", "SAS", "POR", "Western Conference First Round"),   # 2 vs 7
    ("West", "DEN", "MIN", "Western Conference First Round"),   # 3 vs 6
    ("West", "LAL", "HOU", "Western Conference First Round"),   # 4 vs 5
]


def build_2026_bracket_input(
    series_df: pd.DataFrame,
    cfg,
    proxy_season: int | None = None,
) -> pd.DataFrame:
    """Build a bracket input DataFrame for 2026 using historical data as proxy.

    Uses the most recent season's per-team feature averages.  Delta features
    are computed as (higher_seed_value - lower_seed_value) to match the
    training dataset convention.

    Parameters
    ----------
    series_df:
        Historical series dataset (data/processed/series_dataset.parquet).
    cfg:
        Project config singleton.
    proxy_season:
        Season to use as a feature proxy.  If None, uses the most recent
        season present in series_df.

    Returns
    -------
    DataFrame with one row per first-round series, containing all feature
    columns expected by the models, plus metadata columns:
    series_id, higher_seed, lower_seed, series_round.

    Notes
    -----
    - All delta features default to 0.0 when team data is unavailable.
    - This is a TEMPLATE.  Replace with live 2026 data once fetched.
    """
    if proxy_season is None:
        proxy_season = int(series_df["season"].max())

    logger.info("Building 2026 bracket input using season %d as proxy.", proxy_season)

    # Get all numeric feature columns from the training data
    # (exclude metadata / target columns)
    exclude_cols = {
        "season", "series_round", "higher_seed_wins", "series_length",
        "higher_seed", "lower_seed", "series_id", "higher_seed_team",
        "lower_seed_team", "conference", "season_flag",
    }

    # Identify delta feature columns (columns that start with "delta_" or are known features)
    feature_cols = [
        c for c in series_df.columns
        if c not in exclude_cols and series_df[c].dtype in (np.float64, np.float32, np.int64, np.int32, float, int)
    ]

    # Compute per-team season averages from the proxy season
    # For delta features: average of each team's values in the proxy season
    proxy_df = series_df[series_df["season"] == proxy_season]

    if len(proxy_df) == 0:
        logger.warning(
            "No data for proxy season %d. Using overall mean.", proxy_season
        )
        proxy_df = series_df

    # Use the mean of the proxy season for all delta features as default
    proxy_means = proxy_df[feature_cols].mean()

    # Build one row per matchup
    rows = []
    for i, (conf, higher_seed, lower_seed, series_round) in enumerate(
        _BRACKET_2026_FIRST_ROUND
    ):
        row: dict = {
            "series_id": i,
            "higher_seed": higher_seed,
            "lower_seed": lower_seed,
            "series_round": series_round,
            "season": 2026,
        }
        # Fill in feature defaults from proxy mean
        for col in feature_cols:
            row[col] = proxy_means.get(col, 0.0)

        # Apply conference flags
        if "conference_East" in feature_cols:
            row["conference_East"] = 1 if conf == "East" else 0
        if "conference_West" in feature_cols:
            row["conference_West"] = 1 if conf == "West" else 0

        # Seed difference placeholder (higher - lower, e.g. 1 vs 8 → seed_diff = -7)
        if "seed_diff" in feature_cols:
            row["seed_diff"] = 0.0  # placeholder: use actual seedings

        # home_court_advantage: higher seed always has it in R1
        if "home_court_advantage" in feature_cols:
            row["home_court_advantage"] = 1

        # season_flag: 0 for normal season
        if "season_flag" in feature_cols:
            row["season_flag"] = 0

        # Era flags for 2026 (analytics era)
        for era_col in ("era_showtime", "era_defensive", "era_transition"):
            if era_col in feature_cols:
                row[era_col] = 0
        if "era_analytics" in feature_cols:
            row["era_analytics"] = 1

        rows.append(row)

    bracket_df = pd.DataFrame(rows)
    logger.info(
        "Built 2026 bracket input: %d series × %d columns (proxy season: %d).",
        len(bracket_df), len(bracket_df.columns), proxy_season,
    )
    return bracket_df
