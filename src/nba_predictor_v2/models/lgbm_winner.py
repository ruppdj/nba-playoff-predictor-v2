"""
lgbm_winner.py — Primary LightGBM series-winner model with temperature scaling.

Design decisions vs v1:
- Single LightGBM (no stacking) with post-hoc temperature scaling.
- Temperature is fit on a held-out validation window (last 3 seasons of
  training data) so it does not leak from the test fold.
- No balanced class weights by default (config flag ``class_balance.balanced``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from nba_predictor_v2.features.build_dataset import DataQualityError
from nba_predictor_v2.models.calibration import (
    apply_temperature,
    compute_ece,
    fit_temperature,
)
from nba_predictor_v2.evaluation.cv_strategy import playoff_season_cv_splits
from nba_predictor_v2.evaluation.metrics import compute_winner_metrics

# Max null fraction before a feature is dropped entirely.
_MAX_NULL_PCT = 0.05


# ── Feature selection ─────────────────────────────────────────────────────────

def get_feature_cols(df: pd.DataFrame, cfg) -> list[str]:
    """Return intersection of configured feature lists and DataFrame columns.

    Columns that are entirely (or mostly) null in ``df`` are excluded —
    specifically any column where the null fraction exceeds the config
    ``data_quality.max_null_pct`` threshold (default 5 %).

    Parameters
    ----------
    df:
        The series dataset.
    cfg:
        The project config singleton.

    Returns
    -------
    Sorted list of feature column names present in ``df`` with acceptable
    null rates.

    Raises
    ------
    DataQualityError
        If fewer than 20 usable features are found.
    """
    feat_cfg = cfg["features"]
    max_null = cfg["data_quality"].get("max_null_pct", _MAX_NULL_PCT)
    wanted: list[str] = []

    # Flat lists
    for section in ("matchup_deltas", "experience", "player_quality", "momentum", "context"):
        wanted.extend(feat_cfg.get(section, []))

    # Injury features — expand per_side_prefix × fields
    inj = feat_cfg.get("injury", {})
    prefixes = inj.get("per_side_prefix", [])
    fields = inj.get("fields", [])
    for prefix in prefixes:
        for field in fields:
            wanted.append(f"{prefix}{field}")

    # Keep only columns that actually exist in df
    available = [c for c in wanted if c in df.columns]

    # Drop columns with too many nulls
    null_frac = df[available].isnull().mean()
    available = [c for c in available if null_frac[c] <= max_null]

    if len(available) < 20:
        raise DataQualityError(
            f"Only {len(available)} features found in DataFrame after null filtering — "
            f"expected at least 20."
        )

    return sorted(set(available))


# ── Model class ───────────────────────────────────────────────────────────────

class LGBMWinnerModel:
    """LightGBM series-winner classifier with temperature scaling.

    Parameters
    ----------
    cfg:
        Project config singleton (used for feature lists, random_state,
        and class_balance flag).
    """

    def __init__(self, cfg, use_balanced: bool | None = None) -> None:
        """
        Parameters
        ----------
        cfg:
            Project config singleton.
        use_balanced:
            Override for balanced class weights.  If None (default), reads
            the ``modeling.class_balance.balanced`` config flag.  Passing
            ``False`` forces ``class_weight=None`` regardless of config
            (used to compare unweighted vs weighted in the ablation study).
        """
        self.cfg = cfg
        self._override_balanced = use_balanced
        self.feature_cols: list[str] = []
        self.model: lgb.LGBMClassifier | None = None
        self.temperature: float = 1.0

    # -- internals ------------------------------------------------------------

    def _make_lgb(self, class_weight=None) -> lgb.LGBMClassifier:
        rs = self.cfg["modeling"].get("random_state", 42)
        return lgb.LGBMClassifier(
            n_estimators=100,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=15,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight=class_weight,
            verbose=-1,
            random_state=rs,
        )

    def _check_nan(self, X: pd.DataFrame) -> None:
        """Raise DataQualityError if any column still has NaNs after imputation."""
        nan_cols = X.columns[X.isnull().any()].tolist()
        if nan_cols:
            raise DataQualityError(
                f"NaN values remain in feature columns after imputation: {nan_cols}. "
                "Check the imputation step."
            )

    def _use_balanced(self) -> bool:
        if self._override_balanced is not None:
            return self._override_balanced
        return bool(
            self.cfg["modeling"].get("class_balance", {}).get("balanced", False)
        )

    # -- public API -----------------------------------------------------------

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
    ) -> "LGBMWinnerModel":
        """Fit the LightGBM model and calibrate temperature.

        Temperature is fit on ``val_df`` if provided; otherwise on the last
        3 seasons of ``train_df`` (those seasons are withheld from LGB fit).

        Columns with a null fraction > config threshold are excluded by
        ``get_feature_cols``.  Residual nulls (< 5 %) are imputed with the
        training-set median so LightGBM receives no NaN inputs.

        Parameters
        ----------
        train_df:
            Training rows (must include ``season``, ``higher_seed_wins``,
            and all feature columns).
        val_df:
            Optional explicit validation set for temperature fitting.

        Returns
        -------
        self
        """
        self.feature_cols = get_feature_cols(train_df, self.cfg)
        class_weight = "balanced" if self._use_balanced() else None

        # Compute training-median for imputation (fit on full train_df).
        self._train_median = train_df[self.feature_cols].median()

        if val_df is not None:
            # Explicit validation set provided — fit LGB on all train_df,
            # then calibrate temperature on the external val_df.
            lgb_df = train_df
            temp_val = val_df
        else:
            # Fit LGB on ALL training data (no holdout) so the model benefits
            # from the full history available at each CV fold.
            # For temperature calibration, generate pseudo-OOF predictions on
            # the last 3 seasons by fitting a temporary model that excludes
            # those seasons, predicting on them, then discarding the temp model.
            seasons_sorted = sorted(train_df["season"].unique())
            lgb_df = train_df  # main model uses ALL training seasons

            if len(seasons_sorted) > 3:
                val_seasons = seasons_sorted[-3:]
                oof_train_seasons = seasons_sorted[:-3]
            else:
                val_seasons = seasons_sorted
                oof_train_seasons = seasons_sorted

            val_df_inner = train_df[train_df["season"].isin(val_seasons)]
            oof_train_df = train_df[train_df["season"].isin(oof_train_seasons)]

            # Temporary model for temperature calibration.
            X_oof_train = oof_train_df[self.feature_cols].fillna(self._train_median)
            y_oof_train = oof_train_df["higher_seed_wins"].values
            _temp_model = self._make_lgb(class_weight=class_weight)
            _temp_model.fit(X_oof_train, y_oof_train)
            X_val_inner = val_df_inner[self.feature_cols].fillna(self._train_median)
            _val_prob = _temp_model.predict_proba(X_val_inner)[:, 1]
            _val_logits = np.log(
                np.clip(_val_prob, 1e-7, 1 - 1e-7)
                / np.clip(1 - _val_prob, 1e-7, 1 - 1e-7)
            )
            self.temperature = fit_temperature(
                val_df_inner["higher_seed_wins"].values, _val_logits
            )
            del _temp_model

            temp_val = None  # temperature already set

        # Fit the main LGB model on the full training set.
        X_lgb = lgb_df[self.feature_cols].fillna(self._train_median)
        y_lgb = lgb_df["higher_seed_wins"].values
        self._check_nan(X_lgb)

        self.model = self._make_lgb(class_weight=class_weight)
        self.model.fit(X_lgb, y_lgb)

        if temp_val is not None:
            # Fit temperature on explicit external val_df.
            X_val = temp_val[self.feature_cols].fillna(self._train_median)
            y_val = temp_val["higher_seed_wins"].values
            raw_prob = self.model.predict_proba(X_val)[:, 1]
            raw_prob_clipped = np.clip(raw_prob, 1e-7, 1 - 1e-7)
            logits = np.log(raw_prob_clipped / (1.0 - raw_prob_clipped))
            self.temperature = fit_temperature(y_val, logits)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated (n, 2) probability array.

        Parameters
        ----------
        X:
            Feature DataFrame (must include ``self.feature_cols``).

        Returns
        -------
        Array of shape (n, 2) where column 1 is P(higher seed wins).
        """
        if self.model is None:
            raise RuntimeError("Model has not been fit yet.")
        train_median = getattr(self, "_train_median", None)
        X_feat = X[self.feature_cols]
        if train_median is not None:
            X_feat = X_feat.fillna(train_median)
        raw = self.model.predict_proba(X_feat)[:, 1]
        cal = apply_temperature(raw, self.temperature)
        return np.column_stack([1.0 - cal, cal])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return class predictions using threshold 0.5."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= 0.5).astype(int)


# ── Walk-forward CV helper ────────────────────────────────────────────────────

def run_cv(series_df: pd.DataFrame, cfg) -> dict[str, list[float]]:
    """Run walk-forward CV for LGBMWinnerModel and return per-fold metrics.

    Parameters
    ----------
    series_df:
        Full series dataset parquet (loaded externally).
    cfg:
        Project config singleton.

    Returns
    -------
    Dict mapping metric names to lists of per-fold values.
    """
    min_train = cfg["modeling"].get("min_train_seasons", 10)
    splits = playoff_season_cv_splits(series_df, min_train_seasons=min_train)
    pool_scoring = cfg.get("pool_scoring")

    results: dict[str, list] = {
        "fold": [],
        "test_season": [],
        "n_train": [],
        "n_test": [],
        "accuracy": [],
        "naive_accuracy": [],
        "accuracy_vs_naive": [],
        "log_loss": [],
        "brier_score": [],
        "ece": [],
        "upset_recall": [],
        "upset_precision": [],
        "upset_f1": [],
        "pool_expected_points": [],
        "temperature": [],
    }

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_df = series_df.loc[train_idx]
        test_df = series_df.loc[test_idx]
        test_season = test_df["season"].iloc[0]

        model = LGBMWinnerModel(cfg)
        model.fit(train_df)

        y_true = test_df["higher_seed_wins"].values
        y_pred = model.predict(test_df)
        y_prob = model.predict_proba(test_df)[:, 1]
        rounds = test_df["series_round"].tolist()

        m = compute_winner_metrics(
            y_true, y_pred, y_prob,
            rounds=rounds,
            pool_scoring=pool_scoring,
        )

        results["fold"].append(fold_idx)
        results["test_season"].append(test_season)
        results["n_train"].append(len(train_idx))
        results["n_test"].append(len(test_idx))
        for key in (
            "accuracy", "naive_accuracy", "accuracy_vs_naive",
            "log_loss", "brier_score", "ece",
            "upset_recall", "upset_precision", "upset_f1",
            "pool_expected_points",
        ):
            results[key].append(m[key])
        results["temperature"].append(model.temperature)

    return results
