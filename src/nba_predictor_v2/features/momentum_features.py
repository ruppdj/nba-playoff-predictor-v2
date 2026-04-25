"""
momentum_features.py — Recent-form / momentum features from regular-season game logs.

Data source
-----------
data/raw/nba_api/team_game_logs/team_game_logs_all.parquet
    Columns used: GAME_DATE, MATCHUP, WL, PTS, FGM, FGA, FG3M, FG3A, DREB, season
    Season range: 1996–2026 (no data before 1996 → momentum features are NaN for < 1996)

Key design decisions
--------------------
1. Regular-season filter: game logs contain ONLY regular-season games (confirmed by
   Game_ID prefix audit — all prefixes are 0020/0021/0022/0029, none are playoff).
   There are 2 null-WL rows (a postponed game double-entry) — these are dropped.

2. MATCHUP parsing:
       "ATL @ MIA"   → team=ATL (away), opp=MIA
       "ATL vs. NJN" → team=ATL (home), opp=NJN
   is_away = "@" in MATCHUP

3. NRtg proxy per game:
   We self-join on Game_ID to get opponent PTS, then compute point margin
   as PTS - opp_PTS.  This is equivalent to the per-game +/- (NRtg proxy).
   If the join fails for a game (rare), that game's margin = NaN; it is
   excluded from rolling NRtg averages but NOT from win-rate calculations.

4. eFG% per game = (FGM + 0.5 * FG3M) / FGA  (standard formula)
   DRtg proxy per game = not stored per-game; we use opp_PTS / 2.4 * 100 as a
   rough pace-normalized proxy only for the delta trend feature.

5. cutoff_date: if provided, only games up to (and including) that date are used.
   Format: "YYYY-MM-DD" or any string pandas can parse.
   This allows computing "as of playoffs start" features without data leakage.

Null policy
-----------
- Pre-1996 seasons: all momentum features = NaN (no game-log data).
- Teams with < 10 games (e.g. expansion teams mid-season): L10 features = NaN,
  not 0.
- Streaks: counted as signed integers; positive = win streak, negative = loss streak.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from nba_predictor_v2.config import cfg

logger = logging.getLogger(__name__)

# Minimum games required for L10 / L20 computation
_L10_MIN = 5   # if fewer than 5 games available, L10 features = NaN
_L20_MIN = 10  # if fewer than 10 games available, L20 features = NaN

# Regex to split MATCHUP into (team_abbr, opp_abbr)
_MATCHUP_RE = re.compile(r"\s+(?:@|vs\.)\s+")


# ── Public API ────────────────────────────────────────────────────────────────

def compute_team_momentum(
    game_logs: pd.DataFrame,
    season: int,
    team_abbr: str,
    cutoff_date: str | None = None,
) -> dict:
    """Compute momentum features for one (team, season) pair.

    Parameters
    ----------
    game_logs:
        Full game-log DataFrame (all teams, all seasons).  Should already be
        prepared (Team_abbrev parsed) — call prepare_game_logs() first.
    season:
        Season year (e.g. 2023).
    team_abbr:
        Canonical team abbreviation (e.g. "BOS").
    cutoff_date:
        If given, include only games on or before this date.  Used to avoid
        leaking post-series-start data into training features.

    Returns
    -------
    dict with keys:
        L10_Win_pct, L10_NRtg, L10_home_win_pct, L10_away_win_pct,
        current_win_streak, L20_Win_pct, L20_NRtg,
        L10_NRtg_delta, L20_NRtg_delta, L10_eFG_pct_delta, L10_DRtg_delta
    """
    nan_result = _nan_momentum()

    if season < 1996:
        # No game-log data before 1996; pre-1996 is documented fallback → NaN
        return nan_result

    # Filter to this team and season; drop null-WL rows (preseason / postponed)
    mask = (
        (game_logs["season"] == season)
        & (game_logs["Team_abbrev"] == team_abbr)
        & game_logs["WL"].notna()
    )
    logs = game_logs[mask].copy()

    if logs.empty:
        logger.warning("No game logs for %s season %d — momentum = NaN", team_abbr, season)
        return nan_result

    # Apply cutoff date
    if cutoff_date is not None:
        cutoff = pd.Timestamp(cutoff_date)
        logs = logs[logs["GAME_DATE_parsed"] <= cutoff]
        if logs.empty:
            return nan_result

    # Sort ascending by date
    logs = logs.sort_values("GAME_DATE_parsed")

    # Binary win indicator
    logs["win"] = (logs["WL"] == "W").astype(float)

    # Last N rows (most recent games)
    n = len(logs)
    last10 = logs.tail(min(10, n))
    last20 = logs.tail(min(20, n))
    n10 = len(last10)
    n20 = len(last20)

    # ── Win rates ─────────────────────────────────────────────────────────────
    L10_Win_pct = last10["win"].mean() if n10 >= _L10_MIN else np.nan
    L20_Win_pct = last20["win"].mean() if n20 >= _L20_MIN else np.nan

    # ── Home / away splits (last 10) ─────────────────────────────────────────
    home10 = last10[~last10["is_away"]]
    away10 = last10[last10["is_away"]]
    L10_home_win_pct = home10["win"].mean() if len(home10) >= 2 else np.nan
    L10_away_win_pct = away10["win"].mean() if len(away10) >= 2 else np.nan

    # ── NRtg proxy (point margin) ─────────────────────────────────────────────
    L10_NRtg = last10["margin"].mean() if "margin" in last10.columns and n10 >= _L10_MIN else np.nan
    L20_NRtg = last20["margin"].mean() if "margin" in last20.columns and n20 >= _L20_MIN else np.nan

    # ── NRtg deltas (last 10 vs last 20, or last 10 vs previous 10) ──────────
    # L10_NRtg_delta: how much did NRtg improve in last 10 vs games 11-20?
    if n >= 20 and "margin" in logs.columns:
        prev10 = logs.iloc[-20:-10]
        L10_NRtg_delta = L10_NRtg - prev10["margin"].mean() if n10 >= _L10_MIN else np.nan
        L20_NRtg_delta = L20_NRtg - logs.iloc[:-20]["margin"].mean() if n > 20 else np.nan
    else:
        L10_NRtg_delta = np.nan
        L20_NRtg_delta = np.nan

    # ── eFG% per game (last 10 delta vs season avg) ───────────────────────────
    if "eFG_game" in logs.columns:
        L10_eFG_pct_delta = last10["eFG_game"].mean() - logs["eFG_game"].mean() if n10 >= _L10_MIN else np.nan
    else:
        L10_eFG_pct_delta = np.nan

    # ── DRtg proxy delta (last 10 vs season avg) ─────────────────────────────
    if "opp_pts" in logs.columns:
        # Pace-normalized: we just use raw opp_pts as a relative proxy
        L10_DRtg_delta = last10["opp_pts"].mean() - logs["opp_pts"].mean() if n10 >= _L10_MIN else np.nan
        # Negate: lower opp_pts = better defense = positive delta
        L10_DRtg_delta = -L10_DRtg_delta if not np.isnan(L10_DRtg_delta) else np.nan
    else:
        L10_DRtg_delta = np.nan

    # ── Win streak ───────────────────────────────────────────────────────────
    current_win_streak = _compute_streak(logs["WL"].tolist())

    return {
        "L10_Win_pct": L10_Win_pct,
        "L10_NRtg": L10_NRtg,
        "L10_home_win_pct": L10_home_win_pct,
        "L10_away_win_pct": L10_away_win_pct,
        "current_win_streak": current_win_streak,
        "L20_Win_pct": L20_Win_pct,
        "L20_NRtg": L20_NRtg,
        "L10_NRtg_delta": L10_NRtg_delta,
        "L20_NRtg_delta": L20_NRtg_delta,
        "L10_eFG_pct_delta": L10_eFG_pct_delta,
        "L10_DRtg_delta": L10_DRtg_delta,
    }


def prepare_game_logs(raw_logs: pd.DataFrame) -> pd.DataFrame:
    """Parse MATCHUP, compute point margins, and add derived columns.

    Steps
    -----
    1. Drop rows where WL is null (2 rows in 1996-2026 data — postponed game).
    2. Parse MATCHUP → Team_abbrev, opp_abbrev, is_away.
    3. Normalize team abbreviations via config map.
    4. Self-join on Game_ID to get opponent PTS → compute margin and opp_pts.
    5. Compute eFG% per game.
    6. Parse GAME_DATE to datetime.

    Parameters
    ----------
    raw_logs:
        Raw game-log DataFrame (all teams, all seasons).

    Returns
    -------
    pd.DataFrame
        Cleaned and enriched game-log table ready for compute_team_momentum().
    """
    team_map = cfg["team_name_map"]

    logs = raw_logs.copy()

    # Step 1: drop null WL (preseason / postponed — 2 rows confirmed in audit)
    n_before = len(logs)
    logs = logs[logs["WL"].notna()].copy()
    dropped = n_before - len(logs)
    if dropped:
        logger.info("prepare_game_logs: dropped %d rows with null WL", dropped)

    # Step 2: parse MATCHUP → Team_abbrev, opp_abbrev, is_away
    #   "ATL @ MIA"   → team=ATL, opp=MIA, is_away=True
    #   "ATL vs. NJN" → team=ATL, opp=NJN, is_away=False
    parts = logs["MATCHUP"].str.split(_MATCHUP_RE, expand=True, n=1)
    logs["Team_abbrev"] = parts[0].str.strip()
    logs["opp_raw"] = parts[1].str.strip()
    logs["is_away"] = logs["MATCHUP"].str.contains("@", regex=False)

    # Step 3: normalize team names
    def _norm(x: str) -> str:
        return team_map.get(str(x), str(x)) if pd.notna(x) else x

    logs["Team_abbrev"] = logs["Team_abbrev"].map(_norm)
    logs["opp_abbrev"] = logs["opp_raw"].map(_norm)

    # Step 4: self-join on Game_ID to get opponent PTS
    # Build index: (Game_ID, Team_abbrev) → PTS
    pts_index = logs.set_index(["Game_ID", "Team_abbrev"])["PTS"]

    def _opp_pts(row: pd.Series) -> float:
        try:
            return float(pts_index.loc[(row["Game_ID"], row["opp_abbrev"])])
        except KeyError:
            return np.nan

    logs["opp_pts"] = logs.apply(_opp_pts, axis=1)
    logs["margin"] = logs["PTS"].astype(float) - logs["opp_pts"]

    # Step 5: eFG% per game = (FGM + 0.5 * FG3M) / FGA
    fga = logs["FGA"].astype(float)
    logs["eFG_game"] = np.where(
        fga > 0,
        (logs["FGM"].astype(float) + 0.5 * logs["FG3M"].astype(float)) / fga,
        np.nan,
    )

    # Step 6: parse GAME_DATE to datetime
    # Format: "APR 21, 1996" → pandas can parse this
    logs["GAME_DATE_parsed"] = pd.to_datetime(logs["GAME_DATE"], format="%b %d, %Y", errors="coerce")
    null_dates = logs["GAME_DATE_parsed"].isna().sum()
    if null_dates:
        logger.warning("prepare_game_logs: %d GAME_DATE values could not be parsed", null_dates)

    # Drop working columns
    logs = logs.drop(columns=["opp_raw"], errors="ignore")

    logger.info(
        "prepare_game_logs: %d rows, seasons %d–%d",
        len(logs), int(logs["season"].min()), int(logs["season"].max()),
    )
    return logs


def build_all_momentum(
    game_logs_path: Path,
    team_seasons: list[tuple[str, int]],
    cutoff_dates: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Compute momentum features for all (team, season) pairs.

    Parameters
    ----------
    game_logs_path:
        Path to team_game_logs_all.parquet.
    team_seasons:
        List of (team_abbr, season) tuples to compute features for.
    cutoff_dates:
        Optional mapping of season → cutoff_date string.  Passed through to
        compute_team_momentum().  Useful to set "as of playoffs start" dates.

    Returns
    -------
    pd.DataFrame with columns:
        Team_abbrev, season, L10_Win_pct, L10_NRtg, L10_home_win_pct,
        L10_away_win_pct, current_win_streak, L20_Win_pct, L20_NRtg,
        L10_NRtg_delta, L20_NRtg_delta, L10_eFG_pct_delta, L10_DRtg_delta
    """
    raw_logs = pd.read_parquet(game_logs_path)
    prepared = prepare_game_logs(raw_logs)

    rows = []
    for team_abbr, season in team_seasons:
        cutoff = (cutoff_dates or {}).get(season)
        features = compute_team_momentum(prepared, season, team_abbr, cutoff)
        features["Team_abbrev"] = team_abbr
        features["season"] = season
        rows.append(features)

    df = pd.DataFrame(rows)
    logger.info("build_all_momentum: %d (team, season) pairs", len(df))
    return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _nan_momentum() -> dict:
    return {
        "L10_Win_pct": np.nan,
        "L10_NRtg": np.nan,
        "L10_home_win_pct": np.nan,
        "L10_away_win_pct": np.nan,
        "current_win_streak": np.nan,
        "L20_Win_pct": np.nan,
        "L20_NRtg": np.nan,
        "L10_NRtg_delta": np.nan,
        "L20_NRtg_delta": np.nan,
        "L10_eFG_pct_delta": np.nan,
        "L10_DRtg_delta": np.nan,
    }


def _compute_streak(wl_list: list[str]) -> float:
    """Return current streak from most-recent game backwards.

    Positive = win streak, negative = loss streak.
    The most recent game is the LAST element of wl_list.
    """
    if not wl_list:
        return np.nan
    # Walk backwards from the most recent game
    last = wl_list[-1]
    count = 1
    for result in reversed(wl_list[:-1]):
        if result == last:
            count += 1
        else:
            break
    return float(count if last == "W" else -count)
