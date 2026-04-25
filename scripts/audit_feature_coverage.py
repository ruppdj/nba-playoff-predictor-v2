"""
audit_feature_coverage.py — Report feature coverage between config and series_dataset.

Usage
-----
    python scripts/audit_feature_coverage.py

Output
------
Prints a table showing each feature from the config, whether it exists in the
parquet, its null count, and null percentage.  Marks documented expected nulls.

Documented expected nulls
-------------------------
- Competitive_balance_index: 100% null (back-filled after model fit)
- delta_Prior_playoff_win_pct: some nulls for first-year franchises
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow running as a script from the project root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from nba_predictor_v2.config import cfg  # noqa: E402

# ── Expected-null exceptions ─────────────────────────────────────────────────
DOCUMENTED_NULLS = {
    "Competitive_balance_index": "expected — back-filled after model fit",
    "Team_variance":             "expected — series-length model only, computed post-fit",
    "Star_player_variance":      "expected — series-length model only, computed post-fit",
    "Road_performance_gap":      "expected — series-length model only, computed post-fit",
    "delta_Prior_playoff_win_pct": "expected — NaN for first-year franchises (no prior win pct)",
    # Columns not computable from available raw data
    "delta_3P_pct":              "NOT COMPUTABLE — team-level 3P% absent from team_advanced; only 3PAr available",
    # v1 upstream data bugs (column exists in schema but never computed)
    "higher_Rebounding_capacity_pct": "v1 upstream bug — column 100% null in injury_adjusted.parquet; needs injury pipeline fix",
    "lower_Rebounding_capacity_pct":  "v1 upstream bug — column 100% null in injury_adjusted.parquet; needs injury pipeline fix",
}

MOMENTUM_NULL_NOTE = "NaN for pre-1996 seasons only (game logs unavailable before 1996)"


def _collect_config_features() -> list[str]:
    """Flatten all feature names from the config feature lists."""
    features_cfg = cfg["features"]
    names = []

    # Flat lists
    for section in (
        "matchup_deltas", "experience", "player_quality",
        "momentum", "context", "series_length_only",
    ):
        if section in features_cfg:
            names.extend(features_cfg[section])

    # Injury: per_side_prefix × fields
    if "injury" in features_cfg:
        inj = features_cfg["injury"]
        prefixes = inj.get("per_side_prefix", [])
        fields = inj.get("fields", [])
        for prefix in prefixes:
            for field in fields:
                names.append(f"{prefix}{field}")

    return names


def main() -> None:
    # ── Load parquet ─────────────────────────────────────────────────────────
    parquet_path = cfg.project_root / cfg["paths"]["processed"]["series_dataset"]
    if not parquet_path.exists():
        print(f"ERROR: series_dataset.parquet not found at {parquet_path}")
        print("Run:  python -m nba_predictor_v2.features.build_dataset")
        sys.exit(1)

    df = pd.read_parquet(parquet_path)
    n_rows = len(df)
    parquet_cols = set(df.columns)

    # ── Collect config features ───────────────────────────────────────────────
    config_features = _collect_config_features()
    config_set = set(config_features)

    # ── Deduplicate while preserving order ───────────────────────────────────
    seen: set[str] = set()
    ordered_features: list[str] = []
    for f in config_features:
        if f not in seen:
            ordered_features.append(f)
            seen.add(f)

    # ── Also include parquet columns not in config ────────────────────────────
    extra_parquet_cols = [c for c in df.columns if c not in config_set and c not in (
        "season", "team_a", "team_b", "higher_seed", "lower_seed",
        "series_round", "series_winner", "series_length", "higher_seed_wins",
    )]

    all_features = ordered_features + [c for c in extra_parquet_cols if c not in seen]

    # ── Print table ───────────────────────────────────────────────────────────
    col_w = 40
    print()
    print(f"{'Feature':<{col_w}} | {'Config':^8} | {'Parquet':^8} | {'Null Count':^10} | {'Null %':^8} | Note")
    print("-" * (col_w + 70))

    issues = []

    for feat in all_features:
        in_config = "YES" if feat in config_set else "no"
        in_parquet = "YES" if feat in parquet_cols else "NO "

        if feat in parquet_cols:
            n_null = int(df[feat].isna().sum())
            null_pct = n_null / n_rows * 100 if n_rows > 0 else 0.0
        else:
            n_null = n_rows   # all missing
            null_pct = 100.0

        note = ""
        if feat in DOCUMENTED_NULLS:
            note = f"(expected: {DOCUMENTED_NULLS[feat]})"
        elif feat.startswith("delta_L") and "NRtg" in feat:
            note = MOMENTUM_NULL_NOTE if null_pct > 0 else ""
        elif feat not in parquet_cols:
            note = "MISSING FROM PARQUET"
            issues.append(f"Config feature '{feat}' is missing from series_dataset.parquet")
        elif null_pct > 5.0 and feat not in DOCUMENTED_NULLS:
            note = f"WARNING: {null_pct:.1f}% nulls exceeds 5% threshold"
            issues.append(f"'{feat}': {null_pct:.1f}% nulls (threshold 5%)")

        print(
            f"{feat:<{col_w}} | {in_config:^8} | {in_parquet:^8} | {n_null:^10,} | {null_pct:^7.1f}% | {note}"
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print(f"Dataset shape: {n_rows:,} rows × {len(df.columns)} columns")
    season_range = f"{int(df['season'].min())}–{int(df['season'].max())}" if "season" in df.columns else "unknown"
    print(f"Season range: {season_range}")
    print(f"Config features: {len(ordered_features)}")
    print(f"Features in parquet: {sum(1 for f in ordered_features if f in parquet_cols)}/{len(ordered_features)}")
    print(f"Extra parquet columns (not in config): {len(extra_parquet_cols)}")

    # seed_diff special check
    if "seed_diff" in df.columns:
        sd_nulls = int(df["seed_diff"].isna().sum())
        if sd_nulls == 0:
            print(f"\nseed_diff: 0 nulls — CRITICAL BUG FIXED (was 100% null in v1)")
        else:
            print(f"\nWARNING: seed_diff has {sd_nulls} nulls — v1 bug NOT fixed!")
            issues.append(f"seed_diff still has {sd_nulls} nulls")

    if issues:
        print(f"\nISSUES ({len(issues)}):")
        for issue in issues:
            print(f"  [!] {issue}")
    else:
        print("\nAll checks passed.")

    print()


if __name__ == "__main__":
    main()
