"""
calibration.py — Temperature scaling and Expected Calibration Error.

Temperature scaling (Guo et al. 2017) is a single-parameter post-hoc
calibration method.  A scalar T is found that minimises negative
log-likelihood on a held-out validation set by softening (T > 1) or
sharpening (T < 1) the model's confidence.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit as sigmoid


def _logit(p: np.ndarray) -> np.ndarray:
    """Numerically stable logit (inverse sigmoid)."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1.0 - p))


def fit_temperature(y_true: np.ndarray, logits: np.ndarray) -> float:
    """Find scalar temperature T that minimises NLL on a validation set.

    Minimises::

        loss = -mean(y * log(sigmoid(z/T)) + (1-y) * log(1 - sigmoid(z/T)))

    Parameters
    ----------
    y_true:
        Binary labels (1 = higher seed wins, 0 = upset).
    logits:
        Raw log-odds from the model *before* any sigmoid transformation.

    Returns
    -------
    Optimal temperature T in (0.1, 10.0).
    """
    y = np.asarray(y_true, dtype=float)
    z = np.asarray(logits, dtype=float)

    def nll(T: float) -> float:
        p = sigmoid(z / T)
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(result.x)


def apply_temperature(proba: np.ndarray, T: float) -> np.ndarray:
    """Apply temperature scaling to a probability array.

    Parameters
    ----------
    proba:
        Probability estimates in [0, 1].
    T:
        Temperature.  T > 1 softens (moves towards 0.5),
        T < 1 sharpens (moves away from 0.5).

    Returns
    -------
    Calibrated probabilities in [0, 1].
    """
    proba = np.asarray(proba, dtype=float)
    z = _logit(proba)
    return sigmoid(z / T)


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Expected Calibration Error over equal-width probability bins.

    Parameters
    ----------
    y_true:
        Binary ground-truth labels.
    y_prob:
        Predicted probabilities for class 1.
    n_bins:
        Number of equal-width bins (default 10).

    Returns
    -------
    ECE as a float in [0, 1].
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == bins[-1]:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = mask.sum()
        if count == 0:
            continue
        mean_pred = y_prob[mask].mean()
        frac_correct = y_true[mask].mean()
        ece += (count / n) * abs(mean_pred - frac_correct)
    return float(ece)
