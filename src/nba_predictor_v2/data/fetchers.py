"""fetchers.py — Reusable fetch functions for current-season live data.

Covers four data sources needed for current-year predictions:
  1. Basketball Reference — team advanced stats
  2. Basketball Reference — player advanced stats
  3. NBA Stats API — team game logs (with cutoff date support)
  4. Basketball Reference — playoff series results

Rate limits:
  BBall-Ref : 5 s between live requests (same as v1)
  NBA API   : 0.65 s between requests (same as v1)

No silent fallbacks: every fetch function raises on failure.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import date
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import requests_cache
from bs4 import BeautifulSoup

from nba_predictor_v2.config import cfg

logger = logging.getLogger(__name__)

# ── Rate limits & retry settings (from conf/config.yaml) ─────────────────────
_BR_RATE   = float(cfg["scraping"]["bball_ref"]["rate_limit_seconds"])    # 5.0
_BR_RETRY  = int(cfg["scraping"]["bball_ref"]["max_retries"])             # 3
_BR_BACK   = float(cfg["scraping"]["bball_ref"]["retry_backoff_seconds"]) # 30
_BR_BASE   = cfg["scraping"]["bball_ref"]["base_url"]

_API_RATE    = float(cfg["scraping"]["nba_api"]["rate_limit_seconds"])    # 0.65
_API_RETRY   = int(cfg["scraping"]["nba_api"]["max_retries"])             # 3
_API_HEADERS = dict(cfg["scraping"]["nba_api"]["headers"])

# ── HTTP cache for BBall-Ref (prevents re-scraping already-fetched pages) ────
_cache_path = cfg.project_root / cfg["scraping"]["bball_ref"]["cache_name"]
requests_cache.install_cache(
    cache_name=str(_cache_path),
    backend="sqlite",
    expire_after=None,  # immutable historical data — never expire
)


# =============================================================================
# Internal helpers
# =============================================================================


def _normalize_team(name: str) -> str:
    """Map a team name / alias to canonical 3-letter BBall-Ref abbreviation."""
    mapping: dict[str, str] = cfg["team_name_map"]
    if name in mapping:
        return mapping[name]
    # Try stripping trailing asterisks (bball-ref playoff qualifier)
    stripped = name.rstrip("*").strip()
    if stripped in mapping:
        return mapping[stripped]
    logger.warning("Unknown team name: '%s' — leaving as-is", name)
    return name


def _br_get(url: str) -> BeautifulSoup:
    """Fetch a BBall-Ref URL with rate limiting and retries.

    Raises
    ------
    RuntimeError
        If all retries are exhausted or a non-429 HTTP error occurs.
    """
    for attempt in range(_BR_RETRY):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            if not getattr(resp, "from_cache", False):
                logger.debug("BBall-Ref live fetch: %s", url)
                time.sleep(_BR_RATE)
            else:
                logger.debug("BBall-Ref cache hit: %s", url)
            return BeautifulSoup(resp.text, "lxml")
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else None
            if code == 429:
                wait = _BR_BACK * (attempt + 1)
                logger.warning("BBall-Ref rate-limited. Sleeping %ds (attempt %d).", wait, attempt + 1)
                time.sleep(wait)
            else:
                raise RuntimeError(f"BBall-Ref HTTP {code} fetching {url}") from exc
        except requests.RequestException as exc:
            if attempt < _BR_RETRY - 1:
                logger.warning("BBall-Ref request failed (%s). Retrying in %ds.", exc, _BR_BACK)
                time.sleep(_BR_BACK)
            else:
                raise RuntimeError(f"BBall-Ref fetch failed after {_BR_RETRY} attempts: {url}") from exc
    raise RuntimeError(f"All retries exhausted for BBall-Ref URL: {url}")


def _br_parse_table(soup: BeautifulSoup, table_id: str, url: str) -> pd.DataFrame:
    """Extract a named HTML table from a BBall-Ref page.

    Raises
    ------
    RuntimeError
        If the table is not found or cannot be parsed.
    """
    table = soup.find("table", {"id": table_id})
    if table is None:
        # BBall-Ref sometimes hides tables inside HTML comments; unwrap and retry.
        comment_tables = re.findall(r"<!--(.*?)-->", str(soup), re.DOTALL)
        for block in comment_tables:
            inner = BeautifulSoup(block, "lxml")
            table = inner.find("table", {"id": table_id})
            if table is not None:
                break
    if table is None:
        raise RuntimeError(
            f"Table '{table_id}' not found at {url}. "
            "The page layout may have changed or the season data is not yet available."
        )
    try:
        df = pd.read_html(StringIO(str(table)), header=0)[0]
    except Exception as exc:
        raise RuntimeError(f"Failed to parse table '{table_id}' at {url}: {exc}") from exc
    return df


def _api_call(endpoint_cls: Any, **kwargs) -> pd.DataFrame:
    """Call an NBA Stats API endpoint with rate limiting and retries.

    Raises
    ------
    RuntimeError
        If all retries are exhausted.
    """
    for attempt in range(_API_RETRY):
        try:
            result = endpoint_cls(**kwargs, timeout=30, headers=_API_HEADERS)
            time.sleep(_API_RATE)
            return result.get_data_frames()[0]
        except Exception as exc:
            wait = _API_RATE * (2 ** attempt)
            if attempt < _API_RETRY - 1:
                logger.warning(
                    "NBA API call failed (%s). Retrying in %.1fs (attempt %d/%d).",
                    exc, wait, attempt + 1, _API_RETRY,
                )
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"NBA API {endpoint_cls.__name__} failed after {_API_RETRY} attempts: {exc}"
                ) from exc
    raise RuntimeError(f"All retries exhausted for NBA API endpoint: {endpoint_cls.__name__}")


def _season_str(year: int) -> str:
    """Convert season-end year (e.g. 2026) to nba_api format '2025-26'."""
    return f"{year - 1}-{str(year)[-2:]}"


# =============================================================================
# 1. BBall-Ref — Team advanced stats
# =============================================================================


def fetch_team_advanced(season: int) -> pd.DataFrame:
    """Fetch team advanced stats from Basketball Reference for a single season.

    Parameters
    ----------
    season:
        Season end year, e.g. 2026 = the 2025-26 season.

    Returns
    -------
    pd.DataFrame
        One row per team. Includes columns: season, Team, Team_abbrev,
        Pace, ORtg, DRtg, NRtg, eFG%, TOV%, ORB%, FT/FGA, and their
        opponent equivalents (prefixed ``opp_``).

    Raises
    ------
    RuntimeError
        On any network or parsing failure.
    """
    url = f"{_BR_BASE}/leagues/NBA_{season}.html"
    print(f"  Fetching team advanced stats from: {url}")
    soup = _br_get(url)
    df = _br_parse_table(soup, "advanced-team", url)

    # BBall-Ref uses a two-row header; promote first data row if needed.
    if df.columns[0] != "Rk":
        df.columns = df.iloc[0]
        df = df.iloc[1:].reset_index(drop=True)
        df.columns.name = None

    # Drop NaN spacer columns between stat groups.
    df = df.loc[:, df.columns.notna()]

    # Rename duplicate column names: second occurrence of eFG%, TOV%, FT/FGA
    # becomes opp_<name> (the defensive / opponent Four Factors).
    seen: dict[str, int] = {}
    new_cols = []
    for col in df.columns:
        count = seen.get(col, 0) + 1
        seen[col] = count
        new_cols.append(f"opp_{col}" if count == 2 else col)
    df.columns = new_cols

    # Drop repeated header rows, blank rows, and league-average footer.
    df = df[df["Rk"].astype(str) != "Rk"].copy()
    df = df[df["Team"].notna()].copy()
    df = df[df["Team"].astype(str) != "League Average"].copy()

    # Normalize team names.
    df["Team"] = df["Team"].str.replace(r"\*", "", regex=True).str.strip()
    df["Team_abbrev"] = df["Team"].map(_normalize_team)
    df["season"] = season

    return df.reset_index(drop=True)


# =============================================================================
# 2. BBall-Ref — Player advanced stats
# =============================================================================


def fetch_player_advanced(season: int) -> pd.DataFrame:
    """Fetch player advanced stats (BPM, VORP, WS, PER, TS%, USG%) from BBall-Ref.

    Parameters
    ----------
    season:
        Season end year, e.g. 2026.

    Returns
    -------
    pd.DataFrame
        One row per player-team combination (multi-team players appear once
        per team they played for; aggregate rows like '2TM' are dropped).

    Raises
    ------
    RuntimeError
        On any network or parsing failure.
    """
    url = f"{_BR_BASE}/leagues/NBA_{season}_advanced.html"
    print(f"  Fetching player advanced stats from: {url}")
    soup = _br_get(url)
    df = _br_parse_table(soup, "advanced", url)

    # Drop repeated header rows.
    df = df[df["Rk"].astype(str) != "Rk"].copy()
    df = df[df["Player"].notna()].copy()

    # Drop aggregate multi-team rows (2TM, 3TM, etc.).
    df = df[~df["Team"].astype(str).str.match(r"^\d+TM$", na=False)].copy()
    df = df[df["Team"].notna() & (df["Team"].astype(str) != "nan")].copy()

    df["season"] = season
    df["Team_abbrev"] = df["Team"].map(lambda t: _normalize_team(str(t)))

    return df.reset_index(drop=True)


# =============================================================================
# 3. NBA Stats API — Team game logs (with cutoff date filter)
# =============================================================================


def fetch_team_game_logs(season: int, cutoff: date | None = None) -> pd.DataFrame:
    """Fetch all regular-season team game logs via the NBA Stats API.

    Uses ``TeamGameLogs`` (league-wide endpoint) — one call for all 30 teams,
    avoiding the per-team loop that v1 required.

    Parameters
    ----------
    season:
        Season end year, e.g. 2026.
    cutoff:
        If provided, only rows with GAME_DATE < cutoff are returned.

    Returns
    -------
    pd.DataFrame
        One row per team per game. Columns include TEAM_ID, TEAM_ABBREVIATION,
        GAME_DATE, WL, PTS, PLUS_MINUS, etc.  Also adds ``season`` column.

    Raises
    ------
    RuntimeError
        On any network or API failure.
    """
    from nba_api.stats.endpoints.teamgamelogs import TeamGameLogs

    season_str = _season_str(season)
    print(f"  Fetching team game logs via NBA API: season={season_str}")
    df = _api_call(
        TeamGameLogs,
        season_nullable=season_str,
        season_type_nullable="Regular Season",
    )

    if df.empty:
        raise RuntimeError(
            f"NBA API returned empty game logs for season {season_str}. "
            "Check network connectivity and API availability."
        )

    df["season"] = season

    # Normalise date column (may come as string like 'JAN 15, 2026').
    if "GAME_DATE" in df.columns:
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")

    # Apply cutoff filter.
    if cutoff is not None:
        cutoff_ts = pd.Timestamp(cutoff)
        before = len(df)
        df = df[df["GAME_DATE"] < cutoff_ts].copy()
        after = len(df)
        logger.info("Game log cutoff %s: kept %d / %d rows", cutoff, after, before)

    return df.reset_index(drop=True)


# =============================================================================
# 4. BBall-Ref — Playoff series results
# =============================================================================


def fetch_playoff_series(season: int) -> pd.DataFrame:
    """Fetch playoff series results from Basketball Reference.

    Returns one row per series with: season, round, team_a, team_b,
    team_a_wins, team_b_wins, series_winner, series_length.

    Parameters
    ----------
    season:
        Season end year, e.g. 2026.

    Raises
    ------
    RuntimeError
        If the playoff bracket page is unavailable (playoffs not yet started)
        or cannot be parsed.
    """
    url = f"{_BR_BASE}/playoffs/NBA_{season}.html"
    print(f"  Fetching playoff series results from: {url}")
    soup = _br_get(url)

    bracket_div = soup.find("div", {"id": "div_all_playoffs"})
    if bracket_div is None:
        # Try unwrapping from HTML comment (bball-ref sometimes hides it).
        comment_blocks = re.findall(r"<!--(.*?)-->", str(soup), re.DOTALL)
        for block in comment_blocks:
            inner = BeautifulSoup(block, "lxml")
            bracket_div = inner.find("div", {"id": "div_all_playoffs"})
            if bracket_div is not None:
                break

    if bracket_div is None:
        raise RuntimeError(
            f"Could not find playoff bracket (div#div_all_playoffs) at {url}. "
            "Playoffs may not have started yet — use --skip-playoffs to skip this step."
        )

    # Each series row has text like:
    # "Eastern Conference First Round Boston Celtics over Orlando Magic (4-1) Series Stats"
    pattern = re.compile(
        r"^(.*?(?:Finals|Semifinals|First Round))\s+(.+?)\s+over\s+(.+?)\s+\((\d)-(\d)\)",
        re.IGNORECASE,
    )

    rows = []
    for tr in bracket_div.find_all("tr"):
        text = tr.get_text(" ", strip=True)
        m = pattern.match(text)
        if m is None:
            continue
        round_name   = m.group(1).strip()
        winner_name  = m.group(2).strip()
        loser_name   = m.group(3).strip()
        winner_wins  = int(m.group(4))
        loser_wins   = int(m.group(5))
        rows.append(
            {
                "season":        season,
                "round":         round_name,
                "team_a":        _normalize_team(winner_name),
                "team_b":        _normalize_team(loser_name),
                "team_a_wins":   winner_wins,
                "team_b_wins":   loser_wins,
                "series_winner": _normalize_team(winner_name),
                "series_length": winner_wins + loser_wins,
            }
        )

    if not rows:
        raise RuntimeError(
            f"Parsed zero series from playoff bracket at {url}. "
            "Page layout may have changed, or playoffs haven't produced results yet."
        )

    return pd.DataFrame(rows)


# =============================================================================
# Output helpers
# =============================================================================


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to parquet, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("Saved %d rows to %s", len(df), path)


def check_freshness(df: pd.DataFrame, cutoff: date, threshold_days: int = 7) -> bool:
    """Check whether game logs are reasonably fresh relative to the cutoff date.

    Parameters
    ----------
    df:
        Game log DataFrame (must have a GAME_DATE column).
    cutoff:
        The cutoff date used when fetching.
    threshold_days:
        Warn if the latest game date is more than this many days before cutoff.

    Returns
    -------
    bool
        True if data is fresh, False if it's stale (warning printed).
    """
    if "GAME_DATE" not in df.columns or df.empty:
        logger.warning("Cannot check freshness: GAME_DATE column missing or DataFrame is empty.")
        return True  # can't tell — don't block

    latest = pd.to_datetime(df["GAME_DATE"]).max()
    cutoff_ts = pd.Timestamp(cutoff)
    gap_days = (cutoff_ts - latest).days

    print(f"\n  Latest game date in fetched logs: {latest.date()}")

    if gap_days > threshold_days:
        print(
            f"\n  {'=' * 70}\n"
            f"  WARNING: Latest game log ({latest.date()}) is {gap_days} days before\n"
            f"  the cutoff date ({cutoff}). This exceeds the {threshold_days}-day\n"
            f"  freshness threshold. The data may be stale.\n"
            f"  Re-run with --force to proceed anyway, or verify the cutoff date.\n"
            f"  {'=' * 70}\n"
        )
        return False

    print(f"  Freshness OK: gap between latest game and cutoff = {gap_days} day(s).")
    return True
