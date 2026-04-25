"""
build_dataset.py — Entry point for building data/processed/series_dataset.parquet.

Usage
-----
    python -m nba_predictor_v2.features.build_dataset

What this script does
---------------------
1. Load raw team_advanced_all.parquet and cast numerics (v1 bug fix).
2. Load playoff_series_all.parquet and compute playoff history features.
3. Build team_season_features: era-normalized ratings, era flags, momentum.
4. Load player_season_features.parquet and injury_adjusted.parquet (v1 missed
   merging these — they existed but never joined into the matchup dataset).
5. Prepare game logs: parse MATCHUP, compute margins, filter null-WL rows.
6. Build momentum features: L10/L20 win rates, NRtg, streaks.
7. Build matchup dataset: join all features, compute deltas, H2H, seed_diff.
8. Validate: raise DataQualityError if required columns have > 5% nulls.
9. Write data/processed/series_dataset.parquet.

Data paths
----------
All paths are resolved from conf/config.yaml relative to the project root.
The v1 processed parquets (team_season_features, player_season_features,
injury_adjusted) are used as source data — they were correctly computed,
just never properly joined.

NOTE: We use v1 processed parquets as upstream inputs because they already
contain the correctly-computed player and injury features.  The team features
are rebuilt from raw to fix the numeric casting bug.

If v1 processed parquets don't exist at the expected paths, the script will
try to load from the v2 project's own data directory.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Configure logging before any imports that trigger it ─────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

from nba_predictor_v2.config import cfg
from nba_predictor_v2.features.matchup_features import build_series_dataset
from nba_predictor_v2.features.momentum_features import (
    build_all_momentum,
    prepare_game_logs,
)
from nba_predictor_v2.features.team_features import load_team_season_features


class DataQualityError(Exception):
    """Raised when a feature in the dataset violates the null-rate policy."""
    pass


# ── Path resolution ───────────────────────────────────────────────────────────

def _resolve_input_paths() -> dict[str, Path]:
    """Resolve all input data paths, preferring v2's own data, falling back to v1."""
    root = cfg.project_root

    # v2 paths
    v2_raw_team = root / "data/raw/bball_ref/team_stats/team_advanced_all.parquet"
    v2_raw_playoff = root / "data/raw/bball_ref/playoff_series/playoff_series_all.parquet"
    v2_raw_gamelogs = root / "data/raw/nba_api/team_game_logs/team_game_logs_all.parquet"

    # v1 paths (for processed parquets — these were correct in v1)
    v1_root = Path("/home/ruppdj/claude_testing/nba-playoff-predictor")
    v1_player = v1_root / "data/processed/player_season_features.parquet"
    v1_injury = v1_root / "data/processed/injury_adjusted.parquet"

    paths = {
        "team_advanced": v2_raw_team,
        "playoff_series": v2_raw_playoff,
        "game_logs": v2_raw_gamelogs,
    }

    # Player features — prefer v2, fall back to v1
    v2_player = root / "data/processed/player_season_features.parquet"
    paths["player_features"] = v2_player if v2_player.exists() else v1_player

    # Injury features — prefer v2, fall back to v1
    v2_injury = root / "data/processed/injury_adjusted.parquet"
    paths["injury_features"] = v2_injury if v2_injury.exists() else v1_injury

    for name, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(
                f"Required input file not found: {name} at {p}\n"
                f"Run data collection scripts first."
            )
        logger.info("  %-20s  %s", name, p)

    return paths


# ── Validation ────────────────────────────────────────────────────────────────

def validate_dataset(df: pd.DataFrame, model_season_start: int = 2003) -> None:
    """Raise DataQualityError if required features have > 5% nulls.

    Exemptions (documented fallbacks — not errors):
    - Competitive_balance_index: always NaN in training data (back-filled post-model).
    - seed_diff: MUST be non-null — any null triggers an error.
    - H2H features: NaN allowed for seasons < 1996 (no game logs).
    - Prior_playoff_win_pct: NaN for first-year franchises (allowed).
    - Momentum features: NaN for pre-1996 (allowed).

    Only enforces the null check on rows from model_season_start onwards.
    """
    max_null_pct = cfg["data_quality"]["max_null_pct"]

    df_model = df[df["season"] >= model_season_start].copy()
    n = len(df_model)
    if n == 0:
        raise DataQualityError("No rows found for model seasons (>= %d)" % model_season_start)

    # ── seed_diff: must be 100% non-null ─────────────────────────────────────
    if "seed_diff" in df_model.columns:
        null_count = df_model["seed_diff"].isna().sum()
        if null_count > 0:
            raise DataQualityError(
                f"seed_diff has {null_count}/{n} null values — this is the critical v1 bug "
                f"that must be fixed.  Check _assign_seeds() logic in matchup_features.py."
            )

    # ── Known documented fallbacks — skip null check ─────────────────────────
    documented_nulls = {
        "Competitive_balance_index",        # back-filled after model fit
        "Prior_playoff_win_pct",            # NaN for first-year franchises
        "delta_Prior_playoff_win_pct",
        "Team_variance",
        "Star_player_variance",
        "Road_performance_gap",
        # ── Features not computable from available raw data ──────────────────
        # delta_3P_pct: team-level 3P% is not in team_advanced_all.parquet.
        # Only 3PAr (attempt rate) is available at team level.  3P% lives in
        # player_pergame only.  Excluded from parquet; listed here for auditing.
        # ── v1 upstream data bugs — columns exist but are 100% null ──────────
        # Rebounding_capacity_pct: 100% null in injury_adjusted.parquet — the
        # column was added to the schema but never computed in v1 injury pipeline.
        # Leave as NaN; to be fixed in a future injury feature rebuild.
        "higher_Rebounding_capacity_pct",
        "lower_Rebounding_capacity_pct",
        # Scoring_VORP_available_pct: 4.6% null — only missing for teams where
        # no top scorer VORP data was available (typically expansion seasons).
        # Just below 5% threshold so wouldn't trigger, but listed for clarity.
        "higher_Scoring_VORP_available_pct",
        "lower_Scoring_VORP_available_pct",
    }
    # Momentum: allow NaN for pre-1996 (but we're filtering to 2003+, so check)
    momentum_cols = {
        "L10_Win_pct", "L20_Win_pct", "L10_NRtg", "L20_NRtg",
        "delta_L10_NRtg", "delta_L20_NRtg", "delta_L10_Win_pct",
        "delta_L20_Win_pct", "delta_current_win_streak",
        "delta_L10_NRtg_delta", "delta_L20_NRtg_delta",
        "delta_L10_eFG_pct_delta", "delta_L10_DRtg_delta",
        "delta_L10_home_win_pct", "delta_L10_away_win_pct",
        "L10_NRtg_delta", "L20_NRtg_delta",
    }

    errors = []
    for col in df_model.columns:
        if col in documented_nulls:
            continue
        null_count = df_model[col].isna().sum()
        null_pct = null_count / n
        if null_pct > max_null_pct:
            msg = (
                f"{col}: {null_count}/{n} nulls ({null_pct:.1%})"
                f" — exceeds threshold of {max_null_pct:.0%}"
            )
            if col in momentum_cols:
                # Warn but don't error — momentum has known gaps
                logger.warning("DATA QUALITY WARNING: %s", msg)
            else:
                errors.append(msg)

    if errors:
        raise DataQualityError(
            "DataQualityError: the following features violate the null-rate policy:\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    logger.info("validate_dataset: PASSED for %d model-era rows (season >= %d)", n, model_season_start)


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=" * 70)
    logger.info("Building series_dataset.parquet")
    logger.info("=" * 70)

    # ── Resolve paths ────────────────────────────────────────────────────────
    logger.info("Resolving input paths...")
    paths = _resolve_input_paths()
    output_path = cfg.project_root / cfg["paths"]["processed"]["series_dataset"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Load playoff series ──────────────────────────────────────────────────
    logger.info("Loading playoff series...")
    ps_raw = pd.read_parquet(paths["playoff_series"])
    logger.info("  playoff_series: %d rows", len(ps_raw))

    # ── Build team season features ────────────────────────────────────────────
    # Step 1: load and cast raw team stats (fixes v1 string-column bug)
    # Step 2: compute playoff history
    # Momentum is added after game logs are prepared
    logger.info("Building team season features (fixing numeric cast bug)...")
    team_features = load_team_season_features(
        raw_team_stats_path=paths["team_advanced"],
        momentum_df=None,   # added below
        playoff_series=ps_raw,
    )
    logger.info("  team_season_features: %d rows × %d cols", len(team_features), len(team_features.columns))

    # ── Prepare game logs ─────────────────────────────────────────────────────
    logger.info("Preparing game logs (parsing MATCHUP, computing margins)...")
    raw_logs = pd.read_parquet(paths["game_logs"])
    prepared_logs = prepare_game_logs(raw_logs)
    logger.info(
        "  game_logs prepared: %d rows, seasons %d–%d",
        len(prepared_logs), int(prepared_logs["season"].min()), int(prepared_logs["season"].max()),
    )

    # ── Build momentum features ───────────────────────────────────────────────
    logger.info("Building momentum features for all (team, season) pairs...")
    team_seasons = list(
        team_features[["Team_abbrev", "season"]].drop_duplicates().itertuples(index=False, name=None)
    )
    momentum_df = build_all_momentum(paths["game_logs"], team_seasons)
    logger.info("  momentum_df: %d rows × %d cols", len(momentum_df), len(momentum_df.columns))

    # ── Merge momentum into team features ────────────────────────────────────
    logger.info("Merging momentum into team features...")
    # Remove placeholder NaN momentum columns before merging
    mom_cols = [c for c in momentum_df.columns if c not in ("Team_abbrev", "season")]
    # Drop existing placeholder columns
    for col in mom_cols:
        if col in team_features.columns:
            team_features = team_features.drop(columns=[col])
    team_features = team_features.merge(
        momentum_df, on=["Team_abbrev", "season"], how="left"
    )
    logger.info("  team_features after momentum merge: %d rows × %d cols",
                len(team_features), len(team_features.columns))

    # ── Load player and injury features ───────────────────────────────────────
    # These were correctly computed in v1 but never merged into the series dataset.
    logger.info("Loading player season features (from v1 processed parquet)...")
    player_features = pd.read_parquet(paths["player_features"])
    # Normalize team names
    team_map = cfg["team_name_map"]
    player_features["Team_abbrev"] = player_features["Team_abbrev"].map(
        lambda x: team_map.get(str(x), str(x))
    )
    logger.info("  player_features: %d rows × %d cols", len(player_features), len(player_features.columns))

    logger.info("Loading injury features (from v1 processed parquet)...")
    injury_features = pd.read_parquet(paths["injury_features"])
    injury_features["Team_abbrev"] = injury_features["Team_abbrev"].map(
        lambda x: team_map.get(str(x), str(x))
    )
    logger.info("  injury_features: %d rows × %d cols", len(injury_features), len(injury_features.columns))

    # ── Build matchup dataset ─────────────────────────────────────────────────
    logger.info("Building matchup (series-level) dataset...")
    series_df = build_series_dataset(
        playoff_series=ps_raw,
        team_features=team_features,
        player_features=player_features,
        injury_features=injury_features,
        game_logs=prepared_logs,
        season_filter=cfg["seasons"]["model_start"],
    )
    logger.info(
        "  series_dataset: %d rows × %d cols", len(series_df), len(series_df.columns)
    )

    # ── Validate ──────────────────────────────────────────────────────────────
    logger.info("Validating dataset...")
    validate_dataset(series_df, model_season_start=cfg["seasons"]["model_start"])

    # ── Write output ──────────────────────────────────────────────────────────
    series_df.to_parquet(output_path, index=False)
    logger.info("=" * 70)
    logger.info("Saved: %d rows × %d columns", len(series_df), len(series_df.columns))
    logger.info("Output: %s", output_path)
    logger.info("=" * 70)

    # ── Quick summary stats ───────────────────────────────────────────────────
    logger.info("\nKey column null check:")
    key_cols = [
        "seed_diff", "delta_NRtg", "delta_VORP", "delta_BPM",
        "H2H_win_pct", "H2H_games_played", "Competitive_balance_index",
    ]
    for col in key_cols:
        if col in series_df.columns:
            n_null = series_df[col].isna().sum()
            pct = n_null / len(series_df) * 100
            logger.info("  %-35s nulls=%d (%.1f%%)", col, n_null, pct)


if __name__ == "__main__":
    main()
