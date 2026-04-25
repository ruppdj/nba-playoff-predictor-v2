"""
nba_predictor_v2.models — Series-winner and ablation models.
"""

from nba_predictor_v2.models.calibration import (
    apply_temperature,
    compute_ece,
    fit_temperature,
)
from nba_predictor_v2.models.lgbm_winner import (
    LGBMWinnerModel,
    get_feature_cols,
    run_cv,
)
from nba_predictor_v2.models.ablation import (
    NaiveModel,
    LRSparseModel,
    LRFullModel,
    XGBWinnerModel,
    StackingModel,
    UpsetSpecialistModel,
    run_ablation,
)

__all__ = [
    # calibration
    "apply_temperature",
    "compute_ece",
    "fit_temperature",
    # lgbm_winner
    "LGBMWinnerModel",
    "get_feature_cols",
    "run_cv",
    # ablation variants
    "NaiveModel",
    "LRSparseModel",
    "LRFullModel",
    "XGBWinnerModel",
    "StackingModel",
    "UpsetSpecialistModel",
    "run_ablation",
]
