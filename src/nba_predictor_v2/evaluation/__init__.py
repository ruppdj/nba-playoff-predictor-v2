"""
nba_predictor_v2.evaluation — CV strategy and metrics.
"""

from nba_predictor_v2.evaluation.cv_strategy import (
    fold_weights,
    playoff_season_cv_splits,
)
from nba_predictor_v2.evaluation.metrics import compute_winner_metrics

__all__ = [
    "fold_weights",
    "playoff_season_cv_splits",
    "compute_winner_metrics",
]
