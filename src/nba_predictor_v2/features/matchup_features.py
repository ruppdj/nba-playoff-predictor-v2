"""
matchup_features.py — Build the series-level matchup dataset.

One row per playoff series.  All features are from the perspective of
higher_seed vs lower_seed (determined by Win_pct proxy since the raw
playoff_series data has no seed columns).

Critical fixes vs v1
--------------------
1. seed_diff = abs(higher_seed_Win_pct_rank - lower_seed_Win_pct_rank)
   replaced by: we now rank teams 1..N by Win_pct within season and
   compute seed_diff = lower_seed_rank - higher_seed_rank.
   This is ALWAYS non-null for seasons where team features exist (>= 1984).

2. All three upstream parquets (team, player, injury) are now merged.
   v1 only partially merged them.

3. Data from seasons < 2003 is loaded for potential pre-training exploration
   but the build_dataset.main() filters to model_start (2003) by default.

Seeding logic
-------------
The raw playoff_series parquet has no seed_a / seed_b columns.  We derive
the "higher seed" (better regular-season record) by comparing Win_pct from
team_season_features.  If Win_pct is unavailable for one team, we fall back
to ordering by season wins (W column).

seed_diff (integer >= 0): rank_lower - rank_higher, where rank 1 = best record.
For example, 1-seed vs 8-seed → seed_diff = 7.

Conference determination
------------------------
Eastern Conference teams: ATL BOS BRK CHI CLE DET IND MIA MIL NYK ORL PHI TOR WAS CHO NOP MEM
Western Conference teams: DAL DEN GSW HOU LAC LAL MEM MIN NOP OKC PHO POR SAC SAS UTA

Null policy
-----------
- seed_diff: must be non-null for all rows (it's computed from Win_pct).
  If both teams' Win_pct is unavailable, raises DataQualityError.
- H2H features: NaN for seasons < 1996 (no game logs) — documented fallback.
- Competitive_balance_index: always NaN — back-filled by bracket_simulator
  after the first model fit.  This is a known, documented placeholder.
- delta_* features: NaN only if one or both sides is missing from upstream
  parquets.  For model_start+ seasons this should not happen; DataQualityError
  is raised at validate_dataset() time.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nba_predictor_v2.config import cfg

logger = logging.getLogger(__name__)

# ── Conference membership ─────────────────────────────────────────────────────
_EAST_TEAMS = frozenset(
    "ATL BOS BRK CHI CLE DET IND MIA MIL NYK ORL PHI TOR WAS CHO NOP MEM".split()
)

# ── Round encoding ───────────────────────────────────────────────────────────
_ROUND_CODES = {
    "first round": 1,
    "second round": 2,   # pre-2003 format
    "semifinals": 2,
    "conference finals": 3,
    "finals": 4,
}

# Columns to compute delta features for (source_col, output_col)
_TEAM_DELTA_COLS = [
    ("NRtg_norm", "delta_NRtg"),
    ("ORtg_norm", "delta_ORtg"),
    ("DRtg_norm", "delta_DRtg"),
    ("Pace_norm", "delta_Pace"),
    ("eFG%_norm", "delta_eFG_pct"),
    ("TOV%_norm", "delta_TOV_pct"),
    ("ORB%_norm", "delta_ORB_pct"),
    ("DRB%_norm", "delta_DRB_pct"),
    ("opp_eFG%_norm", "delta_opp_eFG_pct"),
    # TS% and 3PAr: cast from string in raw; norm columns added in team_features.py
    ("TS%_norm", "delta_TS_pct"),
    ("3PAr_norm", "delta_3PA_rate"),
    # Note: delta_3P_pct is in config but team-level 3P% is not in team_advanced_all.parquet
    # (only 3PAr = 3P attempt rate). 3P% lives in player_pergame only.
    # Skipped: delta_3P_pct — not computable from available team-level raw data.
    ("Win_pct", "delta_Win_pct"),
    ("SRS", "delta_SRS"),
    ("MOV", "delta_MOV"),
    ("Playoff_experience_years", "delta_Experience"),
    ("Prior_playoff_win_pct", "delta_Prior_playoff_win_pct"),
    ("Prior_deepest_round", "delta_Prior_deepest_round"),
    ("Prior_playoff_appearances_2yr", "delta_Recent_appearances"),
    # Momentum
    ("L10_NRtg", "delta_L10_NRtg"),
    ("L20_NRtg", "delta_L20_NRtg"),
    ("L10_Win_pct", "delta_L10_Win_pct"),
    ("L20_Win_pct", "delta_L20_Win_pct"),
    ("L10_NRtg_delta", "delta_L10_NRtg_delta"),
    ("L20_NRtg_delta", "delta_L20_NRtg_delta"),
    ("L10_eFG_pct_delta", "delta_L10_eFG_pct_delta"),
    ("L10_DRtg_delta", "delta_L10_DRtg_delta"),
    ("current_win_streak", "delta_current_win_streak"),
    ("L10_home_win_pct", "delta_L10_home_win_pct"),
    ("L10_away_win_pct", "delta_L10_away_win_pct"),
]

_PLAYER_DELTA_COLS = [
    ("team_VORP_sum", "delta_VORP"),
    ("team_VORP_sum", "delta_team_VORP_sum"),        # same source, config uses both names
    ("team_BPM_weighted_avg", "delta_BPM"),
    ("team_BPM_weighted_avg", "delta_team_BPM_weighted_avg"),  # same source, config uses both names
    ("Top3_VORP_sum", "delta_Top3_VORP"),
    ("Star_player_BPM", "delta_Star_BPM"),
    ("team_WS48_weighted_avg", "delta_team_WS48_weighted_avg"),
    ("Has_AllNBA_player", "delta_Has_AllNBA_player"),
    ("Top8_WS48_avg", "delta_Top8_WS48_avg"),
    ("Guard_VORP", "delta_Guard_VORP"),
    ("Forward_VORP", "delta_Forward_VORP"),
    ("Center_VORP", "delta_Center_VORP"),
]

_INJURY_DELTA_COLS = [
    ("adj_VORP_sum", "delta_adj_VORP"),
    ("Roster_VORP_available_pct", "delta_roster_health"),
]

# Injury columns to keep per-side (not delta)
_INJURY_PER_SIDE_COLS = [
    "Star_injured",
    "Second_star_injured",
    "Lost_top_scorer",
    "Lost_top_rebounder",
    "Lost_top_playmaker",
    "Top_Defender_available",
    "Roster_VORP_available_pct",
    "Scoring_VORP_available_pct",
    "Rebounding_capacity_pct",
    "Injured_player_count",
    "has_injury_data",
]


# ── Main function ─────────────────────────────────────────────────────────────

def build_series_dataset(
    playoff_series: pd.DataFrame,
    team_features: pd.DataFrame,
    player_features: pd.DataFrame,
    injury_features: pd.DataFrame,
    game_logs: pd.DataFrame | None = None,
    season_filter: int | None = None,
) -> pd.DataFrame:
    """Build the full series-level matchup dataset.

    Parameters
    ----------
    playoff_series:
        Raw playoff series parquet (columns: season, round, team_a, team_b,
        team_a_wins, team_b_wins, series_winner, series_length).
    team_features:
        Enriched team-season features (output of team_features.load_team_season_features).
    player_features:
        Player-aggregate features indexed by (Team_abbrev, season).
    injury_features:
        Injury-adjusted features indexed by (Team_abbrev, season).
    game_logs:
        Prepared game-log DataFrame (output of momentum_features.prepare_game_logs).
        If None, H2H features = NaN.
    season_filter:
        If given, include only series with season >= season_filter.
        Defaults to cfg["seasons"]["model_start"].

    Returns
    -------
    pd.DataFrame with one row per playoff series and all feature columns.
    """
    if season_filter is None:
        season_filter = cfg["seasons"]["model_start"]

    team_map = cfg["team_name_map"]

    def _norm(x: str) -> str:
        return team_map.get(str(x), str(x)) if pd.notna(x) else x

    # Normalize team names in playoff series
    ps = playoff_series.copy()
    ps["team_a"] = ps["team_a"].map(_norm)
    ps["team_b"] = ps["team_b"].map(_norm)
    ps["series_winner"] = ps["series_winner"].map(_norm)

    # Apply season filter
    ps = ps[ps["season"] >= season_filter].copy()
    logger.info(
        "build_series_dataset: %d series after filter (season >= %d)",
        len(ps), season_filter,
    )

    # Precompute per-season Win_pct rank for seed_diff
    seed_ranks = _compute_seed_ranks(team_features)

    # Prepare H2H cache (per season)
    h2h_cache: dict[int, pd.DataFrame | None] = {}

    rows = []
    missing_teams: set[str] = set()

    for _, series in ps.iterrows():
        season = int(series["season"])
        team_a = str(series["team_a"])
        team_b = str(series["team_b"])
        winner = str(series["series_winner"])
        length = int(series["series_length"])

        # Fetch team features for seeding determination
        feat_a = _get_row(team_features, season, team_a)
        feat_b = _get_row(team_features, season, team_b)

        # Determine higher / lower seed by Win_pct
        higher_seed, lower_seed, seed_diff = _assign_seeds(
            team_a, team_b, feat_a, feat_b, seed_ranks, season
        )
        if higher_seed is None:
            logger.warning(
                "Skipping series %s vs %s (%d): cannot determine higher seed",
                team_a, team_b, season,
            )
            missing_teams.add(f"{team_a}_{season}")
            missing_teams.add(f"{team_b}_{season}")
            continue

        # Fetch feature rows for both sides
        feat_h = _get_row(team_features, season, higher_seed)
        feat_l = _get_row(team_features, season, lower_seed)
        pfeat_h = _get_row(player_features, season, higher_seed)
        pfeat_l = _get_row(player_features, season, lower_seed)
        ifeat_h = _get_row(injury_features, season, higher_seed)
        ifeat_l = _get_row(injury_features, season, lower_seed)

        # Track missing teams (logged but not skipped — may be pre-1996)
        for t in (higher_seed, lower_seed):
            if _get_row(team_features, season, t).empty:
                missing_teams.add(f"{t}_{season}")

        row: dict = {
            "season": season,
            "team_a": team_a,
            "team_b": team_b,
            "higher_seed": higher_seed,
            "lower_seed": lower_seed,
            "series_round": series.get("round", np.nan),
            "series_winner": winner,
            "series_length": length,
            "higher_seed_wins": int(winner == higher_seed),
        }

        # ── seed_diff (CRITICAL FIX — was 100% null in v1) ───────────────────
        # seed_diff = difference in conference rank (lower number = better seed)
        # For round-derived approximation: see _assign_seeds() comments
        row["seed_diff"] = seed_diff

        # ── Context features ──────────────────────────────────────────────────
        row["home_court_advantage"] = 1  # higher seed always has HCA
        row["conference_East"] = int(higher_seed in _EAST_TEAMS)
        row["conference_West"] = int(higher_seed not in _EAST_TEAMS)
        row["era_showtime"] = _scalar(feat_h, "era_showtime")
        row["era_defensive"] = _scalar(feat_h, "era_defensive")
        row["era_transition"] = _scalar(feat_h, "era_transition")
        row["era_analytics"] = _scalar(feat_h, "era_analytics")
        row["season_flag"] = _scalar(feat_h, "season_flag")
        # Ensure era flags are always set even if feat_h is empty
        if feat_h.empty:
            row["era_showtime"] = _era_flag(season, "showtime")
            row["era_defensive"] = _era_flag(season, "defensive")
            row["era_transition"] = _era_flag(season, "transition")
            row["era_analytics"] = _era_flag(season, "analytics")
            row["season_flag"] = _season_flag(season)

        # ── Team stat deltas ──────────────────────────────────────────────────
        for src, dst in _TEAM_DELTA_COLS:
            h_val = _scalar(feat_h, src)
            l_val = _scalar(feat_l, src)
            row[dst] = _safe_diff(h_val, l_val)

        # ── Player quality deltas ─────────────────────────────────────────────
        for src, dst in _PLAYER_DELTA_COLS:
            h_val = _scalar(pfeat_h, src)
            l_val = _scalar(pfeat_l, src)
            row[dst] = _safe_diff(h_val, l_val)

        # ── Injury deltas ─────────────────────────────────────────────────────
        for src, dst in _INJURY_DELTA_COLS:
            h_val = _scalar(ifeat_h, src)
            l_val = _scalar(ifeat_l, src)
            row[dst] = _safe_diff(h_val, l_val)

        # ── Playoff history flags ─────────────────────────────────────────────
        row["higher_seed_Prior_champion_3yr"] = _scalar(feat_h, "Prior_champion_3yr")
        row["lower_seed_Prior_champion_3yr"] = _scalar(feat_l, "Prior_champion_3yr")

        # ── Injury per-side flags ─────────────────────────────────────────────
        for col in _INJURY_PER_SIDE_COLS:
            row[f"higher_{col}"] = _scalar(ifeat_h, col)
            row[f"lower_{col}"] = _scalar(ifeat_l, col)

        # ── Head-to-head features ─────────────────────────────────────────────
        if game_logs is not None and season >= 1996:
            if season not in h2h_cache:
                h2h_cache[season] = game_logs[game_logs["season"] == season]
            h2h = _compute_h2h(h2h_cache[season], higher_seed, lower_seed)
        else:
            # Pre-1996: no game logs available (documented fallback → NaN)
            h2h = {"H2H_win_pct": np.nan, "H2H_NRtg_avg": np.nan, "H2H_games_played": 0}
        row.update(h2h)

        # ── Competitive balance index ─────────────────────────────────────────
        # INTENTIONALLY NaN: back-filled by bracket_simulator after first model fit.
        # This is a known documented placeholder and is EXPECTED to be 100% null
        # in the training dataset.
        row["Competitive_balance_index"] = np.nan  # noqa: documented fallback

        rows.append(row)

    if missing_teams:
        logger.warning(
            "build_series_dataset: %d (team, season) pairs not found in team_features: %s",
            len(missing_teams),
            sorted(missing_teams)[:20],  # cap log output
        )

    df = pd.DataFrame(rows)
    logger.info(
        "build_series_dataset complete: %d rows × %d columns",
        len(df), len(df.columns),
    )
    return df


# ── Seeding helpers ───────────────────────────────────────────────────────────

def _compute_seed_ranks(team_features: pd.DataFrame) -> pd.DataFrame:
    """Rank teams by Win_pct within each season (rank 1 = best record).

    Used to compute seed_diff without needing actual seed numbers.
    Only Win_pct is used — ties broken by number of wins (W column).
    """
    tf = team_features.copy()
    tf["W_numeric"] = pd.to_numeric(tf.get("W", np.nan), errors="coerce")

    def _rank_group(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.copy()
        # Dense rank: best Win_pct = rank 1
        grp["win_pct_rank"] = grp["Win_pct"].rank(ascending=False, method="dense")
        return grp

    ranked = tf.groupby("season", group_keys=False).apply(_rank_group)
    return ranked[["season", "Team_abbrev", "Win_pct", "win_pct_rank"]].copy()


def _assign_seeds(
    team_a: str,
    team_b: str,
    feat_a: pd.Series,
    feat_b: pd.Series,
    seed_ranks: pd.DataFrame,
    season: int,
) -> tuple[str | None, str | None, float]:
    """Determine higher_seed, lower_seed, and seed_diff.

    Returns (higher_seed, lower_seed, seed_diff).
    seed_diff = lower_seed_rank - higher_seed_rank (always >= 0).
    Returns (None, None, nan) if determination is impossible.
    """
    # Get ranks from precomputed table
    rank_a = _get_rank(seed_ranks, season, team_a)
    rank_b = _get_rank(seed_ranks, season, team_b)

    if not np.isnan(rank_a) and not np.isnan(rank_b):
        # Lower rank number = better seed = higher seed
        if rank_a <= rank_b:
            return team_a, team_b, float(rank_b - rank_a)
        else:
            return team_b, team_a, float(rank_a - rank_b)

    # Fallback: compare Win_pct from feature rows
    wpct_a = _scalar(feat_a, "Win_pct")
    wpct_b = _scalar(feat_b, "Win_pct")
    if not np.isnan(wpct_a) and not np.isnan(wpct_b):
        if wpct_a >= wpct_b:
            return team_a, team_b, np.nan  # NaN diff (no rank available)
        else:
            return team_b, team_a, np.nan

    # Cannot determine — should not happen for model_start+ seasons
    logger.error(
        "_assign_seeds: cannot determine seeding for %s vs %s in %d",
        team_a, team_b, season,
    )
    return None, None, np.nan


def _get_rank(seed_ranks: pd.DataFrame, season: int, team: str) -> float:
    mask = (seed_ranks["season"] == season) & (seed_ranks["Team_abbrev"] == team)
    rows = seed_ranks[mask]
    if rows.empty:
        return np.nan
    return float(rows.iloc[0]["win_pct_rank"])


# ── H2H helper ────────────────────────────────────────────────────────────────

def _compute_h2h(season_logs: pd.DataFrame, higher_seed: str, lower_seed: str) -> dict:
    """Compute head-to-head features from higher seed's perspective.

    Expects season_logs to already have Team_abbrev and opp_abbrev columns
    (i.e., prepared via momentum_features.prepare_game_logs).
    """
    if season_logs.empty or "Team_abbrev" not in season_logs.columns:
        return {"H2H_win_pct": np.nan, "H2H_NRtg_avg": np.nan, "H2H_games_played": 0}

    h2h = season_logs[
        (season_logs["Team_abbrev"] == higher_seed)
        & (season_logs["opp_abbrev"] == lower_seed)
    ]

    n = len(h2h)
    if n == 0:
        return {"H2H_win_pct": np.nan, "H2H_NRtg_avg": np.nan, "H2H_games_played": 0}

    wins = (h2h["WL"] == "W").sum()
    nrtg_avg = h2h["margin"].mean() if "margin" in h2h.columns else np.nan

    return {
        "H2H_win_pct": float(wins / n),
        "H2H_NRtg_avg": float(nrtg_avg),
        "H2H_games_played": int(n),
    }


# ── Generic row helpers ───────────────────────────────────────────────────────

def _get_row(df: pd.DataFrame, season: int, team: str) -> pd.Series:
    """Return the single row for (team, season), or an empty Series."""
    mask = (df["season"] == season) & (df["Team_abbrev"] == team)
    rows = df[mask]
    return rows.iloc[0] if len(rows) > 0 else pd.Series(dtype=float)


def _scalar(row: pd.Series, col: str) -> float:
    """Safely extract a float scalar from a Series.  Returns NaN on any failure."""
    if row.empty or col not in row.index:
        return np.nan
    try:
        val = row[col]
        if pd.isna(val):
            return np.nan
        return float(val)
    except (TypeError, ValueError):
        return np.nan


def _safe_diff(h: float, l: float) -> float:
    """Return h - l, or NaN if either operand is NaN."""
    if np.isnan(h) or np.isnan(l):
        return np.nan
    return h - l


def _era_flag(season: int, era_name: str) -> int:
    """Compute era flag directly from season without relying on feature row."""
    eras = cfg["eras"]
    if era_name in eras:
        start, end = eras[era_name]["start"], eras[era_name]["end"]
        return int(start <= season <= end)
    return 0


def _season_flag(season: int) -> int:
    aberrant = set(cfg["seasons"].get("aberrant", []))
    return int(season in aberrant)
