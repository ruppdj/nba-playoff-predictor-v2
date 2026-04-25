#!/usr/bin/env python3
"""fetch_current_year.py — Fetch live data for the current NBA season.

Fetches four datasets needed to run predictions for a season that is still in
progress (or just completed):

  1. Team advanced stats      (Basketball Reference)
  2. Player advanced stats    (Basketball Reference)
  3. Team game logs           (NBA Stats API, filtered to --cutoff date)
  4. Playoff series results   (Basketball Reference, skip with --skip-playoffs)

Outputs are written to the v2 data/raw/ directory as per-season parquet files:
  data/raw/bball_ref/team_advanced_{SEASON}.parquet
  data/raw/bball_ref/player_advanced_{SEASON}.parquet
  data/raw/nba_api/team_game_logs_{SEASON}.parquet
  data/raw/bball_ref/playoff_series_{SEASON}.parquet   (unless --skip-playoffs)

Usage examples
--------------
  # Fetch everything for 2026, game logs up to April 20:
  python scripts/fetch_current_year.py --season 2026 --cutoff 2026-04-20

  # Skip playoffs (not finished yet):
  python scripts/fetch_current_year.py --season 2026 --cutoff 2026-04-20 --skip-playoffs

  # Force through the data-freshness warning:
  python scripts/fetch_current_year.py --season 2026 --cutoff 2026-04-20 --skip-playoffs --force

Makefile shortcut:
  make fetch-current SEASON=2026 CUTOFF=2026-04-20
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the project src/ is on sys.path when run as a script directly.
# (Not needed if installed with `pip install -e .`, but harmless either way.)
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from nba_predictor_v2.config import cfg  # noqa: E402
from nba_predictor_v2.data.fetchers import (  # noqa: E402
    check_freshness,
    fetch_player_advanced,
    fetch_playoff_series,
    fetch_team_advanced,
    fetch_team_game_logs,
    save_parquet,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Argument parsing
# =============================================================================


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch current-season NBA data from live sources.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--season",
        type=int,
        default=cfg["seasons"]["current"],
        help="Season end year (e.g. 2026 = the 2025-26 season). Default: %(default)s",
    )
    parser.add_argument(
        "--cutoff",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(),
        default=None,
        help=(
            "YYYY-MM-DD cutoff date for game logs. Only games strictly before "
            "this date are included. Required for mid-season predictions."
        ),
    )
    parser.add_argument(
        "--skip-playoffs",
        action="store_true",
        default=False,
        help="Skip fetching playoff series results (use before playoffs end).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Proceed even if game logs fail the data-freshness check.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print what would be fetched without actually fetching anything.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging.",
    )
    return parser.parse_args()


# =============================================================================
# Output path helpers
# =============================================================================


def _bball_ref_dir() -> Path:
    return cfg.project_root / "data" / "raw" / "bball_ref"


def _nba_api_dir() -> Path:
    return cfg.project_root / "data" / "raw" / "nba_api"


def _team_advanced_path(season: int) -> Path:
    return _bball_ref_dir() / f"team_advanced_{season}.parquet"


def _player_advanced_path(season: int) -> Path:
    return _bball_ref_dir() / f"player_advanced_{season}.parquet"


def _team_game_logs_path(season: int) -> Path:
    return _nba_api_dir() / f"team_game_logs_{season}.parquet"


def _playoff_series_path(season: int) -> Path:
    return _bball_ref_dir() / f"playoff_series_{season}.parquet"


# =============================================================================
# Main logic
# =============================================================================


def main() -> int:  # returns exit code
    args = _parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    season  = args.season
    cutoff  = args.cutoff
    freshness_days = int(cfg["data_quality"]["data_freshness_days"])  # default 7

    _sep = "-" * 70

    print(f"\n{_sep}")
    print(f"  NBA Playoff Predictor v2 — fetch_current_year.py")
    print(f"  Season  : {season}  ({season - 1}-{str(season)[-2:]})")
    print(f"  Cutoff  : {cutoff if cutoff else '(none — all games)'}")
    print(f"  Playoffs: {'SKIP' if args.skip_playoffs else 'fetch'}")
    print(f"  Force   : {args.force}")
    print(f"  Dry run : {args.dry_run}")
    print(f"{_sep}\n")

    if args.dry_run:
        print("DRY RUN — no data will be fetched.\n")
        print("Would fetch:")
        print(f"  [1] Team advanced stats   -> {_team_advanced_path(season)}")
        print(f"  [2] Player advanced stats -> {_player_advanced_path(season)}")
        print(f"  [3] Team game logs (NBA API, cutoff={cutoff}) -> {_team_game_logs_path(season)}")
        if not args.skip_playoffs:
            print(f"  [4] Playoff series results -> {_playoff_series_path(season)}")
        else:
            print("  [4] Playoff series results — SKIPPED (--skip-playoffs)")
        print()
        return 0

    # ------------------------------------------------------------------
    # Step 1: Team advanced stats (BBall-Ref)
    # ------------------------------------------------------------------
    print(f"[1/4] Team advanced stats — Basketball Reference")
    team_adv = fetch_team_advanced(season)
    out_path = _team_advanced_path(season)
    save_parquet(team_adv, out_path)
    print(f"      -> {len(team_adv)} teams  saved to {out_path}\n")

    # ------------------------------------------------------------------
    # Step 2: Player advanced stats (BBall-Ref)
    # ------------------------------------------------------------------
    print(f"[2/4] Player advanced stats — Basketball Reference")
    player_adv = fetch_player_advanced(season)
    out_path = _player_advanced_path(season)
    save_parquet(player_adv, out_path)
    print(f"      -> {len(player_adv)} player-team rows  saved to {out_path}\n")

    # ------------------------------------------------------------------
    # Step 3: Team game logs (NBA Stats API)
    # ------------------------------------------------------------------
    print(f"[3/4] Team game logs — NBA Stats API")
    game_logs = fetch_team_game_logs(season, cutoff=cutoff)
    out_path = _team_game_logs_path(season)
    save_parquet(game_logs, out_path)
    print(f"      -> {len(game_logs)} game-log rows  saved to {out_path}")

    # Freshness check — compare latest game date vs cutoff.
    if cutoff is not None:
        is_fresh = check_freshness(game_logs, cutoff, threshold_days=freshness_days)
        if not is_fresh and not args.force:
            print("  Aborting due to stale data. Re-run with --force to override.")
            return 1
    print()

    # ------------------------------------------------------------------
    # Step 4: Playoff series results (BBall-Ref) — optional
    # ------------------------------------------------------------------
    if args.skip_playoffs:
        print("[4/4] Playoff series results — SKIPPED (--skip-playoffs)\n")
    else:
        print(f"[4/4] Playoff series results — Basketball Reference")
        playoffs = fetch_playoff_series(season)
        out_path = _playoff_series_path(season)
        save_parquet(playoffs, out_path)
        print(f"      -> {len(playoffs)} series  saved to {out_path}\n")

    print(f"{_sep}")
    print("  All fetches complete.")
    print(f"{_sep}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
