"""Statistical confidence for the permeable / not-permeable call.

The regression models predict log PAMPA. To turn a prediction into a *calibrated* binary statement
we use two standard, well-documented tools. Both are fitted on a CALIBRATION set (the validation
split: molecules the saved weights never trained on) and neither needs retraining.

1. Split-conformal prediction interval (Vovk et al. 2005; Lei et al. 2018, JASA).
   interval = prediction +/- q, where q is the ceil((n+1)(1-alpha))/n empirical quantile of the
   absolute calibration residuals. If new molecules are exchangeable with the calibration
   molecules, the interval contains the true value with probability >= 1 - alpha (marginal
   guarantee, no distributional assumptions). The binary call follows directly from the interval:
     * interval entirely >= cutoff      -> "permeable"      (confident)
     * interval entirely <  cutoff      -> "not permeable"  (confident)
     * interval straddles the cutoff    -> "uncertain"      (the data cannot support a call)
   This is a conformal prediction set for the label, so it inherits the same 1 - alpha coverage.

2. Platt scaling (Platt 1999): logistic regression of the true binary label on the predicted
   value, giving P(measured log PAMPA >= cutoff | prediction). It is an empirical calibration
   (no formal guarantee); `classify.py` checks it on the held-out test set with a reliability
   diagram, Brier score and expected calibration error.

Caveats that are real and should be reported: the conformal guarantee is marginal (average over
molecules, not per molecule), the interval has a constant width, and both tools assume a new molecule
resembles the calibration molecules. For molecules far from the training chemistry use the
applicability-domain warning in the app as well.

This module is imported by both `classify.py` (offline evaluation) and `app.py`, so the numbers a
user sees in the app are computed by exactly the code that was evaluated on the test set.
"""
from __future__ import annotations

import json
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cycloperm import config

DEFAULT_CUTOFF = -6.0  # log10 Papp: >= cutoff is "permeable", < cutoff is "not permeable"
ALPHAS = (0.2, 0.1, 0.05)  # 80 %, 90 %, 95 % prediction intervals


def calibration_data_path():
    return config.MODELS_DIR / "calibration_data.csv"


def calibration_meta_path():
    return config.MODELS_DIR / "calibration_meta.json"


def conformal_quantile(abs_residuals, alpha: float) -> float:
    """Finite-sample split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest residual."""
    r = np.sort(np.asarray(abs_residuals, dtype=float))
    n = len(r)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float("inf") if k > n else float(r[k - 1])


class Calibrator:
    """Conformal interval + Platt probability for one predictor (a model or a model average)."""

    def __init__(self, cutoff: float = DEFAULT_CUTOFF):
        self.cutoff = float(cutoff)

    def fit(self, y_pred, y_true) -> "Calibrator":
        y_pred = np.asarray(y_pred, dtype=float)
        y_true = np.asarray(y_true, dtype=float)
        ok = np.isfinite(y_pred) & np.isfinite(y_true)
        y_pred, y_true = y_pred[ok], y_true[ok]
        label = (y_true >= self.cutoff).astype(int)
        if len(label) < 20 or label.min() == label.max():
            raise ValueError("Calibration needs >= 20 molecules and both classes at this cutoff.")
        self.n_ = len(y_pred)
        self.prevalence_ = float(label.mean())
        self._abs_res = np.abs(y_true - y_pred)
        # C is huge, i.e. effectively un-regularised (Platt scaling has just 2 parameters);
        # a finite C avoids the `penalty=None` argument that newer scikit-learn deprecates.
        lr = LogisticRegression(C=1e10, max_iter=5000).fit(y_pred.reshape(-1, 1), label)
        self.slope_, self.intercept_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def quantile(self, alpha: float) -> float:
        """Half-width of the (1 - alpha) prediction interval, in log PAMPA units."""
        return conformal_quantile(self._abs_res, alpha)

    def interval(self, y_pred, alpha: float = 0.1):
        y_pred = np.asarray(y_pred, dtype=float)
        q = self.quantile(alpha)
        return y_pred - q, y_pred + q

    def p_permeable(self, y_pred) -> np.ndarray:
        """Calibrated probability that the measured log PAMPA is >= cutoff."""
        return expit(self.slope_ * np.asarray(y_pred, dtype=float) + self.intercept_)

    def call(self, y_pred, alpha: float = 0.1) -> np.ndarray:
        """'permeable' / 'not permeable' when the whole interval is on one side of the cutoff,
        otherwise 'uncertain'; 'n/a' for missing predictions."""
        y_pred = np.asarray(y_pred, dtype=float)
        lo, hi = self.interval(y_pred, alpha)
        out = np.where(lo >= self.cutoff, "permeable", np.where(hi < self.cutoff, "not permeable", "uncertain"))
        return np.where(np.isnan(y_pred), "n/a", out)


# --------------------------------------------------------------------------- #
# Calibration data written by `classify.py` and read by the app
# --------------------------------------------------------------------------- #
def load_calibration_data() -> pd.DataFrame | None:
    """Validation-set predictions: columns `mol_idx`, `y_true` and one column per model."""
    path = calibration_data_path()
    return pd.read_csv(path) if path.exists() else None


def read_calibration_meta() -> dict:
    path = calibration_meta_path()
    return json.loads(path.read_text()) if path.exists() else {}


def calibrated_models(data: pd.DataFrame | None) -> list[str]:
    return [] if data is None else [c for c in data.columns if c not in ("mol_idx", "y_true")]


def calibrator_for(models: Sequence[str], cutoff: float = DEFAULT_CUTOFF, data: pd.DataFrame | None = None):
    """Calibrator for the average of `models` (same rule as the app's 'Consensus'), or None if
    any of the models has no calibration data."""
    data = load_calibration_data() if data is None else data
    models = list(models)
    if data is None or not models or any(m not in data.columns for m in models):
        return None
    return Calibrator(cutoff).fit(data[models].mean(axis=1), data["y_true"])
