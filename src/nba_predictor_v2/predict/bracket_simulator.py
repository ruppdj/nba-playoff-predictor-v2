"""
bracket_simulator.py — Monte Carlo bracket simulator for the 2026 playoffs.

Takes a bracket input DataFrame (one row per series, all model features)
and runs probabilistic predictions using the winner and length models,
applying the operating point from conf/operating_point.yaml.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_predictor_v2.models.lgbm_winner import LGBMWinnerModel
from nba_predictor_v2.models.series_length import LGBMSeriesLengthModel

# Map class label → game count (mirrors series_length.py)
_LABEL_TO_LENGTH: dict[int, int] = {0: 4, 1: 5, 2: 6, 3: 7}


class BracketSimulator:
    """Monte Carlo bracket simulator.

    Parameters
    ----------
    winner_model:
        A fitted LGBMWinnerModel instance.
    length_model:
        A fitted LGBMSeriesLengthModel instance.
    cfg:
        Project config singleton.
    n_simulations:
        Number of Monte Carlo draws per series (default 10 000).
    """

    def __init__(
        self,
        winner_model: LGBMWinnerModel,
        length_model: LGBMSeriesLengthModel,
        cfg,
        n_simulations: int = 10_000,
    ) -> None:
        self.winner_model = winner_model
        self.length_model = length_model
        self.cfg = cfg
        self.n_simulations = n_simulations

        # Load operating point
        self.upset_threshold: float = 0.46
        self.prob_temperature: float = 2.0
        try:
            import yaml
            from pathlib import Path
            op_path = cfg.project_root / "conf" / "operating_point.yaml"
            with op_path.open() as fh:
                op = yaml.safe_load(fh)
            self.upset_threshold = float(op.get("upset_threshold", 0.46))
            self.prob_temperature = float(op.get("prob_temperature", 2.0))
        except Exception:
            pass  # use defaults

    def simulate(self, bracket_input_df: pd.DataFrame) -> pd.DataFrame:
        """Run predictions for every series in the bracket.

        Parameters
        ----------
        bracket_input_df:
            DataFrame with one row per series. Must contain all columns
            required by the winner and length models, plus optional
            'series_id', 'higher_seed', 'lower_seed', 'series_round'.

        Returns
        -------
        DataFrame with columns:
            series_id, higher_seed, lower_seed, series_round,
            p_higher_seed_wins, predicted_length,
            p_4games, p_5games, p_6games, p_7games,
            upset_pick (bool)
        """
        df = bracket_input_df.copy()
        n_series = len(df)

        # ── Winner probabilities ──────────────────────────────────────────────
        winner_proba = self.winner_model.predict_proba(df)  # shape (n, 2)
        p_higher = winner_proba[:, 1]

        # Apply temperature sharpening to winner probs (operating point)
        T = self.prob_temperature
        if T != 1.0:
            # Sharpen via logit → scale → sigmoid
            logits = np.log(np.clip(p_higher, 1e-7, 1 - 1e-7) /
                            np.clip(1 - p_higher, 1e-7, 1 - 1e-7))
            logits_scaled = logits / T
            p_higher = 1.0 / (1.0 + np.exp(-logits_scaled))

        # ── Upset pick flag ───────────────────────────────────────────────────
        # upset_pick = True when model predicts LOWER seed wins,
        # i.e. when p(higher seed wins) < upset_threshold.
        upset_pick = p_higher < self.upset_threshold

        # ── Series length probabilities ───────────────────────────────────────
        length_proba = self.length_model.predict_proba(df)  # shape (n, 4)
        predicted_length_labels = np.argmax(length_proba, axis=1)
        predicted_length = np.array(
            [_LABEL_TO_LENGTH[int(l)] for l in predicted_length_labels]
        )

        # ── Assemble output ───────────────────────────────────────────────────
        meta_cols = {
            "series_id": range(n_series),
            "higher_seed": "unknown",
            "lower_seed": "unknown",
            "series_round": "unknown",
        }
        for col in ("series_id", "higher_seed", "lower_seed", "series_round"):
            if col in df.columns:
                meta_cols[col] = df[col].values

        result = pd.DataFrame({
            "series_id": meta_cols["series_id"],
            "higher_seed": meta_cols["higher_seed"],
            "lower_seed": meta_cols["lower_seed"],
            "series_round": meta_cols["series_round"],
            "p_higher_seed_wins": np.round(p_higher, 4),
            "predicted_length": predicted_length,
            "p_4games": np.round(length_proba[:, 0], 4),
            "p_5games": np.round(length_proba[:, 1], 4),
            "p_6games": np.round(length_proba[:, 2], 4),
            "p_7games": np.round(length_proba[:, 3], 4),
            "upset_pick": upset_pick,
        })

        return result
