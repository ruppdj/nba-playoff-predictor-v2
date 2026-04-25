"""Grid-search upset_threshold × prob_temperature to maximise pool_expected_points.

Runs walk-forward CV for each (upset_threshold, prob_temperature) combination,
evaluating how the operating point affects pool performance.

Usage:
    python scripts/grid_search_operating_point.py
    python scripts/grid_search_operating_point.py --season-min 2003

Outputs:
    reports/operating_point_grid.csv    — full grid results (1 row per combo)
    conf/operating_point.yaml           — best config
"""

from __future__ import annotations

import argparse
import logging
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Ensure src/ on path when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nba_predictor_v2.config import cfg
from nba_predictor_v2.evaluation.cv_strategy import playoff_season_cv_splits
from nba_predictor_v2.evaluation.metrics import compute_winner_metrics
from nba_predictor_v2.models.lgbm_winner import LGBMWinnerModel

logger = logging.getLogger(__name__)

UPSET_THRESHOLDS = [0.40, 0.43, 0.46, 0.49, 0.50]
PROB_TEMPERATURES = [1.0, 1.2, 1.5, 2.0]


def apply_operating_point(
    raw_proba: np.ndarray,
    prob_temperature: float,
    upset_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply additional temperature softening, then predict with custom threshold.

    Parameters
    ----------
    raw_proba:
        P(higher seed wins) from the already-calibrated model, shape (n,).
    prob_temperature:
        Additional softening factor > 1 compresses toward 0.5.
        Applied ON TOP OF the model's internal temperature scaling.
    upset_threshold:
        Decision boundary for higher-seed win prediction.
        < 0.5 = more aggressive upset picking.

    Returns
    -------
    (softened_proba, predictions)
    """
    clipped = np.clip(raw_proba, 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1.0 - clipped))
    softened = 1.0 / (1.0 + np.exp(-logits / prob_temperature))
    predictions = (softened >= upset_threshold).astype(int)
    return softened, predictions


def run_grid(series_df: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward CV over all (upset_threshold, prob_temperature) combos.

    For each fold we fit LGBMWinnerModel once (temperature=default), then
    apply each operating point to the cached raw probabilities.  This means
    the model is trained once per fold (not once per combo × fold) — efficient.
    """
    min_train = cfg["modeling"].get("min_train_seasons", 10)
    splits = playoff_season_cv_splits(series_df, min_train_seasons=min_train)
    pool_scoring = cfg.get("pool_scoring")

    # Cache per-fold (raw_proba, y_true, rounds) arrays
    fold_cache: list[dict] = []
    logger.info("Pre-training %d CV folds…", len(splits))
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_df = series_df.loc[train_idx]
        test_df = series_df.loc[test_idx]

        model = LGBMWinnerModel(cfg)
        model.fit(train_df)

        # Raw (calibrated) probability from the model
        raw_prob = model.predict_proba(test_df)[:, 1]
        fold_cache.append(
            {
                "fold": fold_idx,
                "test_season": int(test_df["season"].iloc[0]),
                "y_true": test_df["higher_seed_wins"].values,
                "raw_prob": raw_prob,
                "rounds": test_df["series_round"].tolist(),
            }
        )
        logger.info("  Fold %d (season=%d) cached.", fold_idx, fold_cache[-1]["test_season"])

    # Grid search
    rows = []
    for upset_threshold, prob_temperature in product(UPSET_THRESHOLDS, PROB_TEMPERATURES):
        acc_list, acc_naive_list, upset_recall_list = [], [], []
        upset_prec_list, pool_pts_list = [], []

        for fc in fold_cache:
            y_true = fc["y_true"]
            softened, y_pred = apply_operating_point(
                fc["raw_prob"], prob_temperature, upset_threshold
            )
            m = compute_winner_metrics(
                y_true,
                y_pred,
                softened,
                rounds=fc["rounds"],
                pool_scoring=pool_scoring,
            )
            acc_list.append(m["accuracy"])
            acc_naive_list.append(m["naive_accuracy"])
            upset_recall_list.append(m["upset_recall"])
            upset_prec_list.append(m["upset_precision"])
            pool_pts_list.append(m["pool_expected_points"] or 0.0)

        rows.append(
            {
                "upset_threshold": upset_threshold,
                "prob_temperature": prob_temperature,
                "accuracy": np.mean(acc_list),
                "naive_accuracy": np.mean(acc_naive_list),
                "accuracy_vs_naive": np.mean(acc_list) - np.mean(acc_naive_list),
                "upset_recall": np.mean(upset_recall_list),
                "upset_precision": np.mean(upset_prec_list),
                "pool_expected_points": np.mean(pool_pts_list),
                "pool_expected_points_std": np.std(pool_pts_list),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season-min", type=int, default=None,
                        help="Only use series from this season onwards")
    args = parser.parse_args()

    series_path = Path("data/processed/series_dataset.parquet")
    if not series_path.exists():
        raise SystemExit(f"Series dataset not found: {series_path}\nRun 'make process' first.")

    series_df = pd.read_parquet(series_path)
    if args.season_min:
        series_df = series_df[series_df["season"] >= args.season_min].reset_index(drop=True)
    logger.info("Dataset: %d rows, seasons %d–%d",
                len(series_df), series_df["season"].min(), series_df["season"].max())

    grid_df = run_grid(series_df)
    grid_df = grid_df.sort_values("pool_expected_points", ascending=False).reset_index(drop=True)

    # Save full grid
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    grid_path = reports_dir / "operating_point_grid.csv"
    grid_df.to_csv(grid_path, index=False)
    logger.info("Grid saved: %s", grid_path)

    # Print top 10
    print("\n=== Operating Point Grid — Top 10 by pool_expected_points ===")
    print(grid_df.head(10).to_string(index=False, float_format="%.4f"))

    # Save best config
    best = grid_df.iloc[0]
    best_cfg = {
        "upset_threshold": float(best["upset_threshold"]),
        "prob_temperature": float(best["prob_temperature"]),
        "pool_expected_points_cv": float(best["pool_expected_points"]),
        "accuracy_vs_naive": float(best["accuracy_vs_naive"]),
        "upset_recall": float(best["upset_recall"]),
        "upset_precision": float(best["upset_precision"]),
    }
    op_path = Path("conf/operating_point.yaml")
    with open(op_path, "w") as f:
        yaml.dump(best_cfg, f, default_flow_style=False, sort_keys=False)
    logger.info("Best operating point saved: %s", op_path)

    print(f"\nBest: upset_threshold={best['upset_threshold']:.2f}  "
          f"prob_temperature={best['prob_temperature']:.1f}  "
          f"pool_pts={best['pool_expected_points']:.2f}")


if __name__ == "__main__":
    main()
