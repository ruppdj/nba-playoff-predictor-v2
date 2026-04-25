"""
metrics.py — Evaluation metrics for the series-winner and series-length models.

Covers accuracy, calibration (log-loss, Brier, ECE), upset detection,
pool-scoring expected points, and series-length specific metrics.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
)

# Round labels used in pool_scoring config keys
_ROUND_KEY_MAP: dict[str, str] = {
    "Eastern Conference First Round": "first_round",
    "Western Conference First Round": "first_round",
    "Eastern Conference Semifinals": "second_round",
    "Western Conference Semifinals": "second_round",
    "Eastern Conference Finals": "conf_finals",
    "Western Conference Finals": "conf_finals",
    "Finals": "nba_finals",
}


def _ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error over equal-width bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        count = mask.sum()
        if count == 0:
            continue
        mean_pred = y_prob[mask].mean()
        frac_correct = y_true[mask].mean()
        ece_val += (count / n) * abs(mean_pred - frac_correct)
    return float(ece_val)


def compute_winner_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    rounds: list[str] | None = None,
    pool_scoring: dict | None = None,
) -> dict:
    """Compute a comprehensive set of metrics for series-winner predictions.

    Parameters
    ----------
    y_true:
        Ground-truth labels (1 = higher seed wins, 0 = upset).
    y_pred:
        Predicted class labels.
    y_prob:
        Predicted probability that the higher seed wins (class 1).
    rounds:
        Series round label for each row (aligned with y_true / y_pred).
        Required for ``pool_expected_points``.
    pool_scoring:
        Dict loaded from config ``pool_scoring`` section.  Must contain
        ``winner_points`` sub-dict keyed by round slug.

    Returns
    -------
    dict with keys: accuracy, naive_accuracy, accuracy_vs_naive,
    log_loss, brier_score, ece, upset_recall, upset_precision,
    upset_f1, pool_expected_points.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    accuracy = float(accuracy_score(y_true, y_pred))
    # Naive model always predicts higher seed wins (class 1)
    naive_preds = np.ones_like(y_pred)
    naive_accuracy = float(accuracy_score(y_true, naive_preds))
    accuracy_vs_naive = accuracy - naive_accuracy

    ll = float(log_loss(y_true, y_prob))
    bs = float(brier_score_loss(y_true, y_prob))
    ece_val = _ece(y_true, y_prob)

    # Upset = class 0 (lower seed wins).  Recall/precision/F1 on class 0.
    if y_pred.sum() < len(y_pred):  # at least one predicted upset
        upset_recall = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
        upset_precision = float(
            precision_score(y_true, y_pred, pos_label=0, zero_division=0)
        )
        upset_f1 = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    else:
        upset_recall = 0.0
        upset_precision = 0.0
        upset_f1 = 0.0

    # Pool expected points: score winner_points for each correct prediction.
    pool_pts: float | None = None
    if rounds is not None and pool_scoring is not None:
        winner_pts_cfg = pool_scoring.get("winner_points", {})
        total = 0.0
        for label, pred, rnd in zip(y_true, y_pred, rounds):
            rnd_key = _ROUND_KEY_MAP.get(str(rnd), "first_round")
            pts = float(winner_pts_cfg.get(rnd_key, 0))
            if label == pred:
                total += pts
        pool_pts = total

    return {
        "accuracy": accuracy,
        "naive_accuracy": naive_accuracy,
        "accuracy_vs_naive": accuracy_vs_naive,
        "log_loss": ll,
        "brier_score": bs,
        "ece": ece_val,
        "upset_recall": upset_recall,
        "upset_precision": upset_precision,
        "upset_f1": upset_f1,
        "pool_expected_points": pool_pts,
    }


def compute_length_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    rounds: list[str] | None = None,
    pool_scoring: dict | None = None,
) -> dict:
    """Compute evaluation metrics for the series-length model.

    The target variable is the number of games in the series (4, 5, 6, or 7).
    Predictions are also expressed as game counts.

    Parameters
    ----------
    y_true:
        Ground-truth series lengths (4, 5, 6, or 7).
    y_pred:
        Predicted series lengths (4, 5, 6, or 7).
    y_prob:
        Predicted probability array of shape (n, 4) — columns are
        P(4 games), P(5 games), P(6 games), P(7 games).
    rounds:
        Series round label for each row (aligned with y_true / y_pred).
        Required for ``pool_expected_length_points``.
    pool_scoring:
        Dict loaded from config ``pool_scoring`` section.  Must contain
        ``length_points`` sub-dict keyed by round slug.

    Returns
    -------
    dict with keys: exact_accuracy, within1_accuracy, pred_distribution,
    true_distribution, pool_expected_length_points.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    exact_accuracy = float(np.mean(y_true == y_pred))
    within1_accuracy = float(np.mean(np.abs(y_true - y_pred) <= 1))

    # Distribution of predictions and actuals
    pred_dist: dict[int, int] = {}
    true_dist: dict[int, int] = {}
    for length in (4, 5, 6, 7):
        pred_dist[length] = int(np.sum(y_pred == length))
        true_dist[length] = int(np.sum(y_true == length))

    # Pool expected length points: score length_points for each correct prediction
    pool_pts: float | None = None
    if rounds is not None and pool_scoring is not None:
        length_pts_cfg = pool_scoring.get("length_points", {})
        total = 0.0
        for label, pred, rnd in zip(y_true, y_pred, rounds):
            rnd_key = _ROUND_KEY_MAP.get(str(rnd), "first_round")
            pts = float(length_pts_cfg.get(rnd_key, 0))
            if label == pred:
                total += pts
        pool_pts = total

    return {
        "exact_accuracy": exact_accuracy,
        "within1_accuracy": within1_accuracy,
        "pred_distribution": pred_dist,
        "true_distribution": true_dist,
        "pool_expected_length_points": pool_pts,
    }
