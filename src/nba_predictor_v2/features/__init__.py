"""Feature engineering modules for nba_predictor_v2."""

from nba_predictor_v2.features.build_dataset import DataQualityError, main, validate_dataset
from nba_predictor_v2.features.matchup_features import build_series_dataset
from nba_predictor_v2.features.momentum_features import (
    build_all_momentum,
    compute_team_momentum,
    prepare_game_logs,
)
from nba_predictor_v2.features.team_features import (
    add_era_normalized_ratings,
    load_team_season_features,
)

__all__ = [
    "DataQualityError",
    "main",
    "validate_dataset",
    "build_series_dataset",
    "build_all_momentum",
    "compute_team_momentum",
    "prepare_game_logs",
    "add_era_normalized_ratings",
    "load_team_season_features",
]
