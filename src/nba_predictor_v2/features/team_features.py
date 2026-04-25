"""
team_features.py — Build team-season feature table from raw bball-ref data.

Key responsibilities
--------------------
1. Load the raw team_advanced_all.parquet (all columns are object/string — v1 bug fix).
2. Cast every numeric column explicitly — never silently coerce.
3. Compute Win_pct.
4. Add era-normalized z-score ratings within each season:
       NRtg_norm, ORtg_norm, DRtg_norm, Pace_norm, eFG%_norm, TOV%_norm,
       ORB%_norm, DRB%_norm, FT/FGA_norm, opp_eFG%_norm, opp_TOV%_norm,
       SRS_norm, MOV_norm
5. Add era flags and franchise playoff-history features using v1 logic.
6. Add momentum features (L10/L20 win rates and NRtg) from pre-computed game-log
   momentum table if provided, otherwise NaN.
7. Return one row per (Team_abbrev, season), with teams normalized via config map.

All team names are normalized to canonical bball-ref 3-letter abbreviations
(as defined in conf/config.yaml team_name_map) before any join or output.

Null policy
-----------
- Numeric cast failures → NaN, not 0.
- Columns that are legitimately sparse (e.g. Prior_playoff_win_pct for first-year
  franchises) stay NaN.
- Momentum features for pre-1996 seasons are NaN (no game-log data available).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nba_predictor_v2.config import cfg

logger = logging.getLogger(__name__)

# ── Column specs ──────────────────────────────────────────────────────────────

# Columns in team_advanced_all.parquet that must be cast to float.
# All are stored as object/string (confirmed by data audit, v1 bug).
_NUMERIC_COLS = [
    "W", "L", "MOV", "SOS", "SRS",
    "ORtg", "DRtg", "NRtg", "Pace",
    "FTr", "3PAr", "TS%", "eFG%", "TOV%", "ORB%", "FT/FGA",
    "opp_eFG%", "opp_TOV%", "DRB%", "opp_FT/FGA",
]

# Columns to z-score within each season
_NORM_COLS = [
    "NRtg", "ORtg", "DRtg", "Pace",
    "eFG%", "TOV%", "ORB%", "DRB%", "FT/FGA",
    "opp_eFG%", "opp_TOV%", "SRS", "MOV",
    "TS%", "3PAr",  # needed for delta_TS_pct and delta_3PA_rate
]

# Era boundary seasons (inclusive ranges)
_ERA_MAP = {
    "showtime":   (1984, 1994),
    "defensive":  (1995, 2004),
    "transition": (2005, 2014),
    "analytics":  (2015, 9999),
}


# ── Public API ────────────────────────────────────────────────────────────────

def load_team_season_features(
    raw_team_stats_path: Path,
    momentum_df: pd.DataFrame | None = None,
    playoff_series: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load raw team stats, cast numerics, add derived features.

    Parameters
    ----------
    raw_team_stats_path:
        Path to bball_ref/team_stats/team_advanced_all.parquet.
        All columns except 'season' are stored as object — this function
        applies explicit numeric casting (v1 bug fix).
    momentum_df:
        Optional DataFrame of pre-computed momentum features indexed by
        (Team_abbrev, season). If None, momentum columns are set to NaN.
    playoff_series:
        Raw playoff series DataFrame used to compute franchise playoff history.
        Required for Prior_playoff_win_pct etc. If None, history columns = NaN.

    Returns
    -------
    pd.DataFrame
        One row per (Team_abbrev, season) with normalized team names and all
        derived features. Columns match the v2 config feature lists.
    """
    df = _load_raw(raw_team_stats_path)
    df = _cast_numerics(df)
    df = _normalize_team_names(df)
    df = _add_win_pct(df)
    df = add_era_normalized_ratings(df)
    df = _add_era_flags(df)
    df = _add_season_flag(df)

    if playoff_series is not None:
        df = _add_playoff_history(df, playoff_series)
    else:
        for col in [
            "Playoff_experience_years", "Prior_playoff_win_pct",
            "Prior_deepest_round", "Prior_champion_3yr",
            "Prior_playoff_appearances_2yr",
        ]:
            df[col] = np.nan

    if momentum_df is not None and not momentum_df.empty:
        df = _merge_momentum(df, momentum_df)
    else:
        for col in [
            "L10_Win_pct", "L10_NRtg", "L10_home_win_pct", "L10_away_win_pct",
            "current_win_streak", "L20_Win_pct", "L20_NRtg",
            "L10_NRtg_delta", "L20_NRtg_delta",
            "L10_eFG_pct_delta", "L10_DRtg_delta",
        ]:
            df[col] = np.nan

    logger.info("team_season_features: %d rows × %d cols", len(df), len(df.columns))
    return df


def add_era_normalized_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Add z-score normalized ratings within each season.

    For each column C in _NORM_COLS, adds C + '_norm' computed as:
        (C - season_mean(C)) / season_std(C)

    Seasons with std == 0 produce NaN for that column (not 0).
    Existing *_norm columns are overwritten.
    """
    result = df.copy()
    for col in _NORM_COLS:
        if col not in result.columns:
            logger.warning("add_era_normalized_ratings: column '%s' not found, skipping", col)
            continue
        norm_col = f"{col}_norm"
        season_mean = result.groupby("season")[col].transform("mean")
        season_std = result.groupby("season")[col].transform("std")
        # std = 0 → NaN (not 0); ddof default=1 but single-team seasons would be NaN
        result[norm_col] = (result[col] - season_mean) / season_std.replace(0, np.nan)
    return result


# ── Private helpers ───────────────────────────────────────────────────────────

def _load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    logger.debug("Loaded %s: %d rows × %d cols", path.name, len(df), len(df.columns))
    return df


def _cast_numerics(df: pd.DataFrame) -> pd.DataFrame:
    """Explicitly cast numeric columns from object to float.

    v1 bug: team_advanced_all.parquet stores every column as object/string.
    We use pd.to_numeric with errors='coerce' — invalid strings → NaN, not 0.
    W and L are then converted to int where possible (NaN stays float).
    """
    result = df.copy()
    for col in _NUMERIC_COLS:
        if col not in result.columns:
            continue
        result[col] = pd.to_numeric(result[col], errors="coerce")

    # W and L used downstream for win_pct — keep as int where valid
    for col in ("W", "L"):
        if col in result.columns:
            result[col] = result[col].astype("Int64")  # nullable int

    return result


def _normalize_team_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Team_abbrev to canonical 3-letter abbreviations via config map."""
    team_map = cfg["team_name_map"]
    result = df.copy()
    result["Team_abbrev"] = result["Team_abbrev"].map(
        lambda x: team_map.get(str(x), str(x)) if pd.notna(x) else x
    )
    return result


def _add_win_pct(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    w = pd.to_numeric(result["W"], errors="coerce")
    l = pd.to_numeric(result["L"], errors="coerce")
    total = w + l
    result["Win_pct"] = np.where(total > 0, w / total, np.nan)
    return result


def _add_era_flags(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for era_name, (start, end) in _ERA_MAP.items():
        result[f"era_{era_name}"] = ((result["season"] >= start) & (result["season"] <= end)).astype(int)
    return result


def _add_season_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Mark aberrant seasons (lockout, bubble) from config."""
    aberrant = set(cfg["seasons"].get("aberrant", []))
    result = df.copy()
    result["season_flag"] = result["season"].isin(aberrant).astype(int)
    return result


def _add_playoff_history(df: pd.DataFrame, playoff_series: pd.DataFrame) -> pd.DataFrame:
    """Compute franchise playoff history features up to (but not including) each season.

    Features added:
        Playoff_experience_years      — number of prior playoff appearances
        Prior_playoff_win_pct         — cumulative series win rate (NaN if 0 appearances)
        Prior_deepest_round           — deepest round code (0=none,1=R1,2=R2,3=CF,4=F,5=Champ)
        Prior_champion_3yr            — 1 if won title in any of the 3 prior seasons
        Prior_playoff_appearances_2yr — appearances in last 2 seasons

    The round encoding:
        First Round → 1, Semifinals → 2, Conference Finals → 3, Finals → 4, Champion → 5
    """
    result = df.copy()

    # Normalize team names in playoff series
    team_map = cfg["team_name_map"]

    def _norm(x: str) -> str:
        return team_map.get(str(x), str(x))

    ps = playoff_series.copy()
    ps["team_a"] = ps["team_a"].map(_norm)
    ps["team_b"] = ps["team_b"].map(_norm)
    ps["series_winner"] = ps["series_winner"].map(_norm)

    # Encode deepest round
    def _encode_round(r: str) -> int:
        r_lower = str(r).lower()
        if "first round" in r_lower:
            return 1
        if "semifinal" in r_lower:
            return 2
        if "conference final" in r_lower:
            return 3
        if r_lower == "finals":
            return 4
        return 0

    ps["round_code"] = ps["round"].map(_encode_round)
    ps["is_champion"] = (ps["series_winner"] == ps["team_a"]) & (ps["round_code"] == 4)
    # Correct: check if a team is the champion  — they appear in the Finals and won
    # Actually Finals winner appears as team_a or team_b in the Finals row
    ps["champ_team"] = np.where(ps["round_code"] == 4, ps["series_winner"], np.nan)

    # Build set of (team, season) where team appeared and whether they won
    appearances: dict[tuple[str, int], list[int]] = {}  # (team, season) -> [round_codes]
    wins: dict[tuple[str, int], int] = {}
    series_count: dict[tuple[str, int], int] = {}

    for _, row in ps.iterrows():
        season = int(row["season"])
        for side in ("team_a", "team_b"):
            team = row[side]
            key = (team, season)
            appearances.setdefault(key, [])
            appearances[key].append(int(row["round_code"]))
        # Track winner series wins
        winner = row["series_winner"]
        wkey = (winner, season)
        wins[wkey] = wins.get(wkey, 0) + 1
        # Track total series per team per season
        for side in ("team_a", "team_b"):
            t = row[side]
            sk = (t, season)
            series_count[sk] = series_count.get(sk, 0) + 1

    # Champion seasons by team
    champ_seasons: dict[str, list[int]] = {}
    for _, row in ps[ps["round_code"] == 4].iterrows():
        winner = row["series_winner"]
        champ_seasons.setdefault(winner, []).append(int(row["season"]))

    def _compute_history(team: str, season: int) -> dict:
        # Count prior seasons
        prior_seasons = [s for (t, s), _ in appearances.items() if t == team and s < season]
        exp = len(set(prior_seasons))

        # Win pct across all prior series
        total_series = sum(
            v for (t, s), v in series_count.items() if t == team and s < season
        )
        total_wins = sum(
            v for (t, s), v in wins.items() if t == team and s < season
        )
        wpct = (total_wins / total_series) if total_series > 0 else np.nan

        # Deepest round in any prior season
        all_rounds = [
            r
            for (t, s), rs in appearances.items()
            if t == team and s < season
            for r in rs
        ]
        # If they won the championship (Finals round = 4 and won), code as 5
        champ_prior = [s for s in champ_seasons.get(team, []) if s < season]
        deepest = max(all_rounds) if all_rounds else 0
        if champ_prior:
            deepest = 5  # champion

        # Champion in last 3 years
        prior_3 = [s for s in champ_seasons.get(team, []) if season - 3 <= s < season]
        champion_3yr = 1 if prior_3 else 0

        # Appearances in last 2 seasons
        recent_2 = len(set(s for s in prior_seasons if season - 2 <= s < season))

        return {
            "Playoff_experience_years": exp,
            "Prior_playoff_win_pct": wpct,
            "Prior_deepest_round": deepest,
            "Prior_champion_3yr": champion_3yr,
            "Prior_playoff_appearances_2yr": recent_2,
        }

    hist_rows = []
    for _, row in result.iterrows():
        h = _compute_history(row["Team_abbrev"], row["season"])
        hist_rows.append(h)

    hist_df = pd.DataFrame(hist_rows, index=result.index)
    for col in hist_df.columns:
        result[col] = hist_df[col]

    return result


def _merge_momentum(df: pd.DataFrame, momentum_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join pre-computed momentum features onto the team-season table."""
    merge_cols = ["Team_abbrev", "season"]
    result = df.merge(
        momentum_df[
            [c for c in momentum_df.columns if c not in df.columns or c in merge_cols]
        ],
        on=merge_cols,
        how="left",
    )
    return result
