#!/usr/bin/env python3
"""
run_full_bracket.py — 2026 NBA Playoff full bracket prediction (all 4 rounds).

Data cutoff: 2026-04-19 (tournament start; regular-season stats only).
No playoff game data is used; all features come from the 2025-26 regular season.

Usage:
    cd /home/ruppdj/claude_testing/nba-playoff-predictor-v2
    python scripts/run_full_bracket.py

Pipeline:
  1. Loads 2026 regular-season team, player, and injury features.
  2. Computes momentum features from game logs through 2026-04-19.
  3. Trains winner and series-length models on 2003-2025 historical data.
  4. Simulates all 4 playoff rounds, advancing the predicted winner each round.
  5. Prints round-by-round results and a full bracket summary.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from nba_predictor_v2.config import cfg
from nba_predictor_v2.features.team_features import load_team_season_features
from nba_predictor_v2.features.momentum_features import prepare_game_logs, compute_team_momentum
from nba_predictor_v2.features.matchup_features import (
    _TEAM_DELTA_COLS,
    _PLAYER_DELTA_COLS,
    _INJURY_DELTA_COLS,
    _INJURY_PER_SIDE_COLS,
    _EAST_TEAMS,
    _compute_h2h,
    _compute_seed_ranks,
    _assign_seeds,
)
from nba_predictor_v2.models.lgbm_winner import LGBMWinnerModel
from nba_predictor_v2.models.series_length import LGBMSeriesLengthModel

logging.basicConfig(level=logging.WARNING, format="%(levelname)s — %(message)s")

CUTOFF_DATE = "2026-04-19"
SEASON = 2026
_LABEL_TO_GAMES = {0: 4, 1: 5, 2: 6, 3: 7}

# ── 2026 Playoff Bracket (confirmed) ──────────────────────────────────────────
# Format: (conference, team_a, conf_seed_a, team_b, conf_seed_b)
_R1_BRACKET: list[tuple[str, str, int, str, int]] = [
    ("East", "DET", 1, "ORL", 8),
    ("East", "BOS", 2, "PHI", 7),
    ("East", "NYK", 3, "ATL", 6),
    ("East", "CLE", 4, "TOR", 5),
    ("West", "OKC", 1, "PHO", 8),
    ("West", "SAS", 2, "POR", 7),
    ("West", "DEN", 3, "MIN", 6),
    ("West", "LAL", 4, "HOU", 5),
]

# Later-round pairing indices into the previous round's results list
_R2_PAIRS = [(0, 3), (1, 2), (4, 7), (5, 6)]  # winner(1v8) vs winner(4v5), etc.
_R3_PAIRS = [(0, 1), (2, 3)]                    # East semis winners, West semis winners

_ROUND_LABEL: dict[tuple[int, str], str] = {
    (1, "East"): "Eastern Conference First Round",
    (1, "West"): "Western Conference First Round",
    (2, "East"): "Eastern Conference Semifinals",
    (2, "West"): "Western Conference Semifinals",
    (3, "East"): "Eastern Conference Finals",
    (3, "West"): "Western Conference Finals",
    (4, "East"): "NBA Finals",
    (4, "West"): "NBA Finals",
}

# Conf seed for each playoff team (used for display only)
_CONF_SEED: dict[str, int] = {
    "DET": 1, "ORL": 8, "BOS": 2, "PHI": 7, "NYK": 3, "ATL": 6, "CLE": 4, "TOR": 5,
    "OKC": 1, "PHO": 8, "SAS": 2, "POR": 7, "DEN": 3, "MIN": 6, "LAL": 4, "HOU": 5,
}


# ── Feature loading ────────────────────────────────────────────────────────────

def _load_features(
    playoff_teams: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all 2026 feature tables needed for bracket prediction."""
    root = cfg.project_root

    playoff_series = pd.read_parquet(
        root / "data/raw/bball_ref/playoff_series/playoff_series_all.parquet"
    )

    # Momentum: compute per-playoff-team from 2026 game logs with cutoff.
    # Use the all-seasons file — it has consistent column casing for prepare_game_logs().
    raw_logs = pd.read_parquet(root / "data/raw/nba_api/team_game_logs/team_game_logs_all.parquet")
    prepared_logs = prepare_game_logs(raw_logs)

    momentum_rows = []
    for team in playoff_teams:
        m = compute_team_momentum(prepared_logs, SEASON, team, cutoff_date=CUTOFF_DATE)
        m["Team_abbrev"] = team
        m["season"] = SEASON
        momentum_rows.append(m)
    momentum_df = pd.DataFrame(momentum_rows)

    team_feats = load_team_season_features(
        root / "data/raw/bball_ref/team_stats/team_advanced_all.parquet",
        momentum_df=momentum_df,
        playoff_series=playoff_series,
    )

    # Player features (VORP, BPM, WS48 per team)
    v2_player = root / "data/processed/player_season_features.parquet"
    v1_player = Path(
        "/home/ruppdj/claude_testing/nba-playoff-predictor"
        "/data/processed/player_season_features.parquet"
    )
    player_feats = pd.read_parquet(v2_player if v2_player.exists() else v1_player)

    # Injury features
    v2_injury = root / "data/processed/injury_adjusted.parquet"
    v1_injury = Path(
        "/home/ruppdj/claude_testing/nba-playoff-predictor"
        "/data/processed/injury_adjusted.parquet"
    )
    injury_feats = pd.read_parquet(v2_injury if v2_injury.exists() else v1_injury)

    return team_feats, player_feats, injury_feats, prepared_logs


# ── Matchup row builder ────────────────────────────────────────────────────────

def _row(df: pd.DataFrame, team: str) -> pd.Series:
    mask = (df["season"] == SEASON) & (df["Team_abbrev"] == team)
    rows = df[mask]
    return rows.iloc[0] if not rows.empty else pd.Series(dtype=float)


def _sc(row: pd.Series, col: str) -> float:
    if row.empty or col not in row.index:
        return np.nan
    val = row[col]
    return float(val) if pd.notna(val) else np.nan


def _diff(h: float, l: float) -> float:
    return np.nan if (np.isnan(h) or np.isnan(l)) else h - l


def _build_matchup_row(
    higher: str,
    lower: str,
    seed_diff: float,
    conf: str,
    round_label: str,
    team_feats: pd.DataFrame,
    player_feats: pd.DataFrame,
    injury_feats: pd.DataFrame,
    prepared_logs: pd.DataFrame,
) -> dict:
    feat_h = _row(team_feats, higher)
    feat_l = _row(team_feats, lower)
    pfeat_h = _row(player_feats, higher)
    pfeat_l = _row(player_feats, lower)
    ifeat_h = _row(injury_feats, higher)
    ifeat_l = _row(injury_feats, lower)

    row: dict = {
        "season": SEASON,
        "higher_seed": higher,
        "lower_seed": lower,
        "series_round": round_label,
        "seed_diff": seed_diff,
        "home_court_advantage": 1,
        "conference_East": int(higher in _EAST_TEAMS),
        "conference_West": int(higher not in _EAST_TEAMS),
        "era_showtime": 0,
        "era_defensive": 0,
        "era_transition": 0,
        "era_analytics": 1,
        "season_flag": 0,
    }

    for src, dst in _TEAM_DELTA_COLS:
        row[dst] = _diff(_sc(feat_h, src), _sc(feat_l, src))

    for src, dst in _PLAYER_DELTA_COLS:
        row[dst] = _diff(_sc(pfeat_h, src), _sc(pfeat_l, src))

    for src, dst in _INJURY_DELTA_COLS:
        row[dst] = _diff(_sc(ifeat_h, src), _sc(ifeat_l, src))

    row["higher_seed_Prior_champion_3yr"] = _sc(feat_h, "Prior_champion_3yr")
    row["lower_seed_Prior_champion_3yr"] = _sc(feat_l, "Prior_champion_3yr")

    for col in _INJURY_PER_SIDE_COLS:
        row[f"higher_{col}"] = _sc(ifeat_h, col)
        row[f"lower_{col}"] = _sc(ifeat_l, col)

    season_logs = prepared_logs[prepared_logs["season"] == SEASON]
    row.update(_compute_h2h(season_logs, higher, lower))
    row["Competitive_balance_index"] = np.nan

    return row


# ── Probability helpers ────────────────────────────────────────────────────────

def _apply_temperature(raw_prob: float, T: float) -> float:
    if T == 1.0:
        return raw_prob
    clipped = np.clip(raw_prob, 1e-7, 1 - 1e-7)
    logit = np.log(clipped / (1 - clipped)) / T
    return float(1.0 / (1.0 + np.exp(-logit)))


# ── Round simulator ────────────────────────────────────────────────────────────

def _simulate_round(
    matchups: list[dict],
    round_num: int,
    seed_ranks: pd.DataFrame,
    winner_model: LGBMWinnerModel,
    length_model: LGBMSeriesLengthModel,
    team_feats: pd.DataFrame,
    player_feats: pd.DataFrame,
    injury_feats: pd.DataFrame,
    prepared_logs: pd.DataFrame,
    upset_threshold: float,
    temperature: float,
) -> list[dict]:
    """Predict every series in the round. Returns list of result dicts."""
    results = []
    for m in matchups:
        team_a, team_b = m["team_a"], m["team_b"]
        conf = m.get("conf", "East")

        feat_a = _row(team_feats, team_a)
        feat_b = _row(team_feats, team_b)
        higher, lower, seed_diff = _assign_seeds(
            team_a, team_b, feat_a, feat_b, seed_ranks, SEASON
        )
        if higher is None:
            higher, lower, seed_diff = team_a, team_b, 0.0

        round_label = _ROUND_LABEL.get((round_num, conf), "NBA Finals")
        feat_row = _build_matchup_row(
            higher, lower, seed_diff, conf, round_label,
            team_feats, player_feats, injury_feats, prepared_logs,
        )
        feat_df = pd.DataFrame([feat_row])

        raw_p = float(winner_model.predict_proba(feat_df)[:, 1][0])
        p_higher = _apply_temperature(raw_p, temperature)
        upset = p_higher < upset_threshold

        length_proba = length_model.predict_proba(feat_df)[0]
        pred_length = _LABEL_TO_GAMES[int(np.argmax(length_proba))]

        results.append({
            "round": round_num,
            "conf": conf,
            "higher": higher,
            "lower": lower,
            "p_higher": round(p_higher, 3),
            "pred_length": pred_length,
            "upset": upset,
            "winner": lower if upset else higher,
            "round_label": round_label,
        })
    return results


# ── Output formatting ──────────────────────────────────────────────────────────

_SEP = "─" * 64

_ROUND_HEADER = {
    1: "ROUND 1 — FIRST ROUND",
    2: "ROUND 2 — CONFERENCE SEMIFINALS",
    3: "ROUND 3 — CONFERENCE FINALS",
    4: "NBA FINALS",
}


def _fmt_team(team: str, round_num: int) -> str:
    seed = _CONF_SEED.get(team)
    if round_num == 1 and seed is not None:
        return f"[{seed}] {team}"
    return team


def _print_round(results: list[dict], round_num: int) -> None:
    print(f"\n{_SEP}")
    print(f"  {_ROUND_HEADER[round_num]}")
    print(_SEP)

    if round_num < 4:
        for conf_label, conf_key in (("EASTERN CONFERENCE", "East"), ("WESTERN CONFERENCE", "West")):
            conf_results = [r for r in results if r["conf"] == conf_key]
            if not conf_results:
                continue
            print(f"  {conf_label}")
            for r in conf_results:
                _print_series(r, round_num)
            print()
    else:
        for r in results:
            _print_series(r, round_num)
        print()


def _print_series(r: dict, round_num: int) -> None:
    h = _fmt_team(r["higher"], round_num)
    l = _fmt_team(r["lower"], round_num)
    p = r["p_higher"]
    winner = r["winner"]
    length = r["pred_length"]
    upset_flag = "  ← UPSET PICK" if r["upset"] else ""
    print(
        f"    {h:<14}  vs  {l:<14}  "
        f"P({r['higher']} wins)={p:.3f}   →  {winner} in {length}g{upset_flag}"
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    playoff_teams = [t for _, ta, _, tb, _ in _R1_BRACKET for t in (ta, tb)]

    print("=" * 64)
    print("  2026 NBA PLAYOFF BRACKET PREDICTION")
    print(f"  Data cutoff : {CUTOFF_DATE}  (regular season only; no playoff data)")
    print("=" * 64)

    print("\nLoading 2026 features...")
    team_feats, player_feats, injury_feats, prepared_logs = _load_features(playoff_teams)
    seed_ranks = _compute_seed_ranks(team_feats)

    series_df = pd.read_parquet(
        cfg.project_root / "data/processed/series_dataset.parquet"
    )
    print(
        f"Training models on {int(series_df['season'].min())}–"
        f"{int(series_df['season'].max())} data  ({len(series_df)} series)..."
    )

    winner_model = LGBMWinnerModel(cfg)
    winner_model.fit(series_df)
    length_model = LGBMSeriesLengthModel(cfg)
    length_model.fit(series_df)

    op_path = cfg.project_root / "conf/operating_point.yaml"
    with op_path.open() as fh:
        op = yaml.safe_load(fh)
    upset_threshold = float(op.get("upset_threshold", 0.46))
    temperature = float(op.get("prob_temperature", 2.0))
    print(f"Operating point: threshold={upset_threshold}, T={temperature}")

    sim_kwargs = dict(
        seed_ranks=seed_ranks,
        winner_model=winner_model,
        length_model=length_model,
        team_feats=team_feats,
        player_feats=player_feats,
        injury_feats=injury_feats,
        prepared_logs=prepared_logs,
        upset_threshold=upset_threshold,
        temperature=temperature,
    )

    # ── Round 1 ───────────────────────────────────────────────────────────────
    r1_matchups = [
        {"team_a": ta, "team_b": tb, "conf": conf}
        for conf, ta, _, tb, _ in _R1_BRACKET
    ]
    r1 = _simulate_round(r1_matchups, 1, **sim_kwargs)
    _print_round(r1, 1)

    # ── Round 2 ───────────────────────────────────────────────────────────────
    r2_matchups = [
        {"team_a": r1[i]["winner"], "team_b": r1[j]["winner"], "conf": r1[i]["conf"]}
        for i, j in _R2_PAIRS
    ]
    r2 = _simulate_round(r2_matchups, 2, **sim_kwargs)
    _print_round(r2, 2)

    # ── Round 3 — Conference Finals ────────────────────────────────────────────
    r3_matchups = [
        {"team_a": r2[i]["winner"], "team_b": r2[j]["winner"], "conf": r2[i]["conf"]}
        for i, j in _R3_PAIRS
    ]
    r3 = _simulate_round(r3_matchups, 3, **sim_kwargs)
    _print_round(r3, 3)

    # ── Round 4 — NBA Finals ───────────────────────────────────────────────────
    east_finalist = r3[0]["winner"]
    west_finalist = r3[1]["winner"]
    # Higher seed (better record) plays at home; conf flag follows higher seed
    r4_matchups = [
        {"team_a": east_finalist, "team_b": west_finalist, "conf": "East"}
    ]
    r4 = _simulate_round(r4_matchups, 4, **sim_kwargs)
    _print_round(r4, 4)

    # ── Champion ───────────────────────────────────────────────────────────────
    champion = r4[0]["winner"]
    print("=" * 64)
    print(f"  2026 PREDICTED CHAMPION:  {champion}")
    print("=" * 64)

    # ── Full bracket summary table ─────────────────────────────────────────────
    all_results = r1 + r2 + r3 + r4
    rows = []
    for r in all_results:
        rows.append({
            "Round": r["round"],
            "Matchup": f"{r['higher']} vs {r['lower']}",
            "P(higher wins)": r["p_higher"],
            "Predicted winner": r["winner"],
            "Pred length": r["pred_length"],
            "Upset pick": "YES" if r["upset"] else "",
        })
    summary_df = pd.DataFrame(rows)
    print("\nFull bracket summary:")
    print(summary_df.to_string(index=False))

    # Save to predictions directory
    out_path = cfg.project_root / "data/predictions/2026/full_bracket_prediction.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
