"""
series_length.py — LightGBM series-length model with softmax temperature scaling.

Predicts the number of games in a playoff series (4, 5, 6, or 7) as a
4-class classification problem.  Temperature scaling is applied via a
per-class softmax rescaling step, fit on the last 3 seasons of each
training window to avoid leakage.

Design notes
------------
- Same LightGBM hyperparams as LGBMWinnerModel for consistency.
- Uses all winner-model features plus length-specific extras from
  cfg.features.series_length_only (Competitive_balance_index, Team_variance,
  Star_player_variance, Road_performance_gap).
- Competitive_balance_index is often all-null (not yet computed); it is
  dropped with a WARNING rather than raising an error.
- No silent fallbacks: missing series_length column → ValueError;
  fewer than 20 training rows → DataQualityError.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from nba_predictor_v2.features.build_dataset import DataQualityError
from nba_predictor_v2.evaluation.cv_strategy import playoff_season_cv_splits
from nba_predictor_v2.evaluation.metrics import compute_length_metrics

logger = logging.getLogger(__name__)

# Mapping from game-count to 0-based class label
_LENGTH_TO_LABEL: dict[int, int] = {4: 0, 5: 1, 6: 2, 7: 3}
_LABEL_TO_LENGTH: dict[int, int] = {0: 4, 1: 5, 2: 6, 3: 7}

# Max null fraction before a feature is dropped entirely
_MAX_NULL_PCT = 0.05


# ── Temperature scaling for multiclass ───────────────────────────────────────

def fit_temperature_multiclass(
    y_true: np.ndarray,
    logits: np.ndarray,
) -> float:
    """Find scalar temperature T minimising cross-entropy on held-out data.

    Applies ``softmax(logits / T)`` and minimises negative log-likelihood.

    Parameters
    ----------
    y_true:
        Integer class labels (0–3, corresponding to 4–7 games).
    logits:
        Raw logits array of shape (n, 4) before any softmax transformation.

    Returns
    -------
    Optimal scalar temperature T in (0.1, 10.0).
    """
    y = np.asarray(y_true, dtype=int)
    Z = np.asarray(logits, dtype=float)
    n = len(y)

    def nll(T: float) -> float:
        probs = softmax(Z / T, axis=1)
        probs = np.clip(probs, 1e-7, 1.0)
        # Log-likelihood of correct class only
        correct_probs = probs[np.arange(n), y]
        return float(-np.mean(np.log(correct_probs)))

    result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(result.x)


def apply_temperature_multiclass(
    probs: np.ndarray,
    T: float,
) -> np.ndarray:
    """Apply softmax temperature scaling to a (n, 4) probability array.

    Parameters
    ----------
    probs:
        Raw probability array of shape (n, 4).  Each row need not sum to 1
        before this call (they will after).
    T:
        Temperature scalar.

    Returns
    -------
    Calibrated probability array of shape (n, 4) with rows summing to 1.
    """
    probs = np.asarray(probs, dtype=float)
    # Back-compute logits via log, then rescale and re-normalise
    log_probs = np.log(np.clip(probs, 1e-7, 1.0))
    return softmax(log_probs / T, axis=1)


# ── Feature selection ─────────────────────────────────────────────────────────

def get_length_feature_cols(df: pd.DataFrame, cfg) -> list[str]:
    """Return feature columns for the length model.

    Includes all winner-model features plus length-specific extras defined
    in ``cfg.features.series_length_only``.  Columns absent from ``df`` or
    exceeding the null-rate threshold are dropped.  ``Competitive_balance_index``
    is silently dropped with a WARNING if all-null.

    Parameters
    ----------
    df:
        Series dataset DataFrame.
    cfg:
        Project config singleton.

    Returns
    -------
    Sorted list of usable feature column names.

    Raises
    ------
    DataQualityError
        If fewer than 20 usable features remain after null filtering.
    """
    feat_cfg = cfg["features"]
    max_null = cfg["data_quality"].get("max_null_pct", _MAX_NULL_PCT)
    wanted: list[str] = []

    # Base winner features (same sections as LGBMWinnerModel)
    for section in ("matchup_deltas", "experience", "player_quality", "momentum", "context"):
        wanted.extend(feat_cfg.get(section, []))

    # Injury features — expand per_side_prefix × fields
    inj = feat_cfg.get("injury", {})
    prefixes = inj.get("per_side_prefix", [])
    fields = inj.get("fields", [])
    for prefix in prefixes:
        for field in fields:
            wanted.append(f"{prefix}{field}")

    # Length-specific extras
    length_only = feat_cfg.get("series_length_only", [])
    wanted.extend(length_only)

    # Keep only columns that actually exist in df
    available = [c for c in wanted if c in df.columns]

    # Compute null fraction on available columns
    null_frac = df[available].isnull().mean()

    # Special handling for Competitive_balance_index: warn and drop if all-null
    cbi = "Competitive_balance_index"
    if cbi in available:
        if null_frac[cbi] >= 1.0:
            logger.warning(
                "Competitive_balance_index is entirely null — dropping from features. "
                "This is expected until the feature is computed."
            )
            available = [c for c in available if c != cbi]
            null_frac = null_frac.drop(cbi, errors="ignore")
        elif null_frac[cbi] > max_null:
            logger.warning(
                "Competitive_balance_index null fraction %.1f%% exceeds threshold — dropping.",
                null_frac[cbi] * 100,
            )
            available = [c for c in available if c != cbi]
            null_frac = null_frac.drop(cbi, errors="ignore")

    # Drop any remaining columns with too many nulls
    available = [c for c in available if null_frac.get(c, 0.0) <= max_null]

    if len(available) < 20:
        raise DataQualityError(
            f"Only {len(available)} features found in DataFrame after null filtering — "
            "expected at least 20."
        )

    return sorted(set(available))


# ── Model class ───────────────────────────────────────────────────────────────

class LGBMSeriesLengthModel:
    """LightGBM 4-class series-length classifier with temperature scaling.

    Predicts the number of games a playoff series lasts: 4, 5, 6, or 7.

    Parameters
    ----------
    cfg:
        Project config singleton.
    """

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.feature_cols: list[str] = []
        self.model: lgb.LGBMClassifier | None = None
        self.temperature: float = 1.0
        self._train_median: pd.Series | None = None

    # -- internals ------------------------------------------------------------

    def _make_lgb(self) -> lgb.LGBMClassifier:
        rs = self.cfg["modeling"].get("random_state", 42)
        return lgb.LGBMClassifier(
            objective="multiclass",
            num_class=4,
            n_estimators=100,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=15,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            verbose=-1,
            random_state=rs,
        )

    def _encode_target(self, series_df: pd.DataFrame) -> np.ndarray:
        """Map series_length column (4/5/6/7) to class labels (0/1/2/3)."""
        return series_df["series_length"].map(_LENGTH_TO_LABEL).values

    def _check_series_length_col(self, df: pd.DataFrame) -> None:
        if "series_length" not in df.columns:
            raise ValueError(
                "series_length column not found in DataFrame. "
                "This column is required for the series-length model."
            )

    def _check_min_samples(self, df: pd.DataFrame) -> None:
        if len(df) < 20:
            raise DataQualityError(
                f"Only {len(df)} training samples after filtering — "
                "need at least 20 to fit the series-length model."
            )

    def _get_logits(self, X: pd.DataFrame) -> np.ndarray:
        """Return raw pre-softmax logits from LightGBM predict_proba."""
        if self.model is None:
            raise RuntimeError("Model has not been fit yet.")
        X_feat = X[self.feature_cols]
        if self._train_median is not None:
            X_feat = X_feat.fillna(self._train_median)
        # LightGBM predict_proba returns calibrated probabilities;
        # we convert back to log-space to treat as logits for temperature scaling.
        raw_probs = self.model.predict_proba(X_feat)
        return np.log(np.clip(raw_probs, 1e-7, 1.0))

    # -- public API -----------------------------------------------------------

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
    ) -> "LGBMSeriesLengthModel":
        """Fit the LightGBM model and calibrate softmax temperature.

        Temperature is fit on ``val_df`` if provided; otherwise on the last
        3 seasons of ``train_df`` (those seasons are withheld from LGB fit
        for a temporary temperature-calibration model, but the main model
        trains on the full ``train_df``).

        Parameters
        ----------
        train_df:
            Training rows. Must contain ``season``, ``series_length``,
            and all feature columns.
        val_df:
            Optional explicit validation set for temperature fitting.

        Returns
        -------
        self
        """
        self._check_series_length_col(train_df)
        self._check_min_samples(train_df)

        self.feature_cols = get_length_feature_cols(train_df, self.cfg)
        self._train_median = train_df[self.feature_cols].median()

        if val_df is not None:
            lgb_df = train_df
            temp_val = val_df
        else:
            # Use last 3 seasons as pseudo-validation for temperature calibration.
            # Main model trains on ALL seasons.
            seasons_sorted = sorted(train_df["season"].unique())
            lgb_df = train_df

            if len(seasons_sorted) > 3:
                val_seasons = seasons_sorted[-3:]
                oof_train_seasons = seasons_sorted[:-3]
            else:
                val_seasons = seasons_sorted
                oof_train_seasons = seasons_sorted

            val_df_inner = train_df[train_df["season"].isin(val_seasons)]
            oof_train_df = train_df[train_df["season"].isin(oof_train_seasons)]

            # Fit temporary model on pre-validation seasons for temperature calibration
            X_oof_train = oof_train_df[self.feature_cols].fillna(self._train_median)
            y_oof_train = self._encode_target(oof_train_df)
            _temp_model = self._make_lgb()
            _temp_model.fit(X_oof_train, y_oof_train)

            # Get logits on validation window
            X_val_inner = val_df_inner[self.feature_cols].fillna(self._train_median)
            _val_raw_probs = _temp_model.predict_proba(X_val_inner)
            _val_logits = np.log(np.clip(_val_raw_probs, 1e-7, 1.0))
            y_val_inner = self._encode_target(val_df_inner)

            self.temperature = fit_temperature_multiclass(y_val_inner, _val_logits)
            del _temp_model

            temp_val = None  # temperature already set

        # Fit main model on full training data
        X_lgb = lgb_df[self.feature_cols].fillna(self._train_median)
        y_lgb = self._encode_target(lgb_df)
        self.model = self._make_lgb()
        self.model.fit(X_lgb, y_lgb)

        if temp_val is not None:
            # Fit temperature on explicit external val_df
            self._check_series_length_col(temp_val)
            X_val = temp_val[self.feature_cols].fillna(self._train_median)
            y_val = self._encode_target(temp_val)
            raw_probs = self.model.predict_proba(X_val)
            val_logits = np.log(np.clip(raw_probs, 1e-7, 1.0))
            self.temperature = fit_temperature_multiclass(y_val, val_logits)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated (n, 4) probability array.

        Columns correspond to P(4 games), P(5 games), P(6 games), P(7 games).

        Parameters
        ----------
        X:
            Feature DataFrame (must include ``self.feature_cols``).

        Returns
        -------
        Array of shape (n, 4).
        """
        logits = self._get_logits(X)
        return apply_temperature_multiclass(
            np.exp(logits),  # convert log-probs back to probs first
            self.temperature,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return most likely series length (4, 5, 6, or 7).

        Parameters
        ----------
        X:
            Feature DataFrame.

        Returns
        -------
        Array of predicted game counts.
        """
        proba = self.predict_proba(X)
        labels = np.argmax(proba, axis=1)
        return np.array([_LABEL_TO_LENGTH[int(l)] for l in labels])


# ── Walk-forward CV helper ────────────────────────────────────────────────────

def run_cv(series_df: pd.DataFrame, cfg) -> dict[str, list]:
    """Run walk-forward CV for LGBMSeriesLengthModel and return per-fold metrics.

    Parameters
    ----------
    series_df:
        Full series dataset (must contain ``series_length`` and ``season``).
    cfg:
        Project config singleton.

    Returns
    -------
    Dict mapping metric names to lists of per-fold values.
    """
    if "series_length" not in series_df.columns:
        raise ValueError(
            "series_length column not found in DataFrame. "
            "Cannot run CV for the series-length model."
        )

    min_train = cfg["modeling"].get("min_train_seasons", 10)
    splits = playoff_season_cv_splits(series_df, min_train_seasons=min_train)
    pool_scoring = cfg.get("pool_scoring")

    results: dict[str, list] = {
        "fold": [],
        "test_season": [],
        "n_train": [],
        "n_test": [],
        "exact_accuracy": [],
        "within1_accuracy": [],
        "pool_expected_length_points": [],
        "temperature": [],
        # Per-length prediction counts (lists of dicts)
        "pred_distribution": [],
        "true_distribution": [],
    }

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_df = series_df.loc[train_idx]
        test_df = series_df.loc[test_idx]
        test_season = test_df["season"].iloc[0]

        model = LGBMSeriesLengthModel(cfg)
        model.fit(train_df)

        y_true = test_df["series_length"].values
        y_pred = model.predict(test_df)
        y_prob = model.predict_proba(test_df)
        rounds = test_df["series_round"].tolist() if "series_round" in test_df.columns else None

        m = compute_length_metrics(
            y_true, y_pred, y_prob,
            rounds=rounds,
            pool_scoring=pool_scoring,
        )

        results["fold"].append(fold_idx)
        results["test_season"].append(test_season)
        results["n_train"].append(len(train_idx))
        results["n_test"].append(len(test_idx))
        results["exact_accuracy"].append(m["exact_accuracy"])
        results["within1_accuracy"].append(m["within1_accuracy"])
        results["pool_expected_length_points"].append(m["pool_expected_length_points"])
        results["temperature"].append(model.temperature)
        results["pred_distribution"].append(m["pred_distribution"])
        results["true_distribution"].append(m["true_distribution"])

        logger.info(
            "Fold %d | season=%s | n_test=%d | exact=%.3f | within1=%.3f | T=%.3f",
            fold_idx, test_season, len(test_idx),
            m["exact_accuracy"], m["within1_accuracy"], model.temperature,
        )

    return results
