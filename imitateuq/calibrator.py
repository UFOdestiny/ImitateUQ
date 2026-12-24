"""The calibrator of ImitateUQ (paper Section 3.3, "Information Gain-Guided Calibration"; Appendix "Calibration and
Correction"). Fit on a validation split, applied once to a held-out split.

Scalar calibrators act on the probe score s only: Platt scaling (PS), temperature scaling (TS), and isotonic
regression (ISO); they provide the base prediction.

``BinMixCalibrator`` starts from the base prediction s_base (the scalar calibrator with the lowest 5-fold NLL),
corrects it with an L2 logistic regression s_re on [s; evidence], mixes the two with one weight per quantile bin of the
corrected prediction (21-point grid, binary cross-entropy; a zero weight is allowed), and applies a final
isotonic or Platt map. The base and corrected predictions that the mixing weights and the final map are fit on are
five-fold out-of-fold predictions (cross-fitting), which removes their in-sample optimism.

``CVSelectedCalibrator`` chooses its capacity on the fitting split by inner 5-fold log-loss among: isotonic on s
only, a strongly regularized logistic regression, cross-fitted ``BinMixCalibrator`` at two regularization
strengths (isotonic or Platt final map), and shallow gradient boosting with a cross-fitted isotonic map.

``ImitateUQCalibrator`` (the calibrator of ImitateUQ and ImitateUQ + Judge) adds one candidate to the same inner
cross-validation: a logistic regression on s and the compact evidence only (judge output, imitation outputs,
second-probe score).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

EPS = 1e-6
SEED = 2026


def _clip(p):
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)


def _logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def nll(y, p):
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _n_folds(y, folds):
    return max(2, min(folds, int(min(np.bincount(y, minlength=2)))))


def out_of_fold(fit_predict, n, y, folds=5, seed=SEED):
    """Out-of-fold predictions; ``fit_predict(train_idx, test_idx)`` returns predictions for ``test_idx``."""
    out = np.zeros(n)
    for tr, te in StratifiedKFold(_n_folds(y, folds), shuffle=True, random_state=seed).split(np.zeros(n), y):
        out[te] = fit_predict(tr, te)
    return out


class Platt:
    def fit(self, s, y):
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(s).reshape(-1, 1), y)
        return self

    def predict(self, s):
        return _clip(self.m.predict_proba(np.asarray(s).reshape(-1, 1))[:, 1])


class Temperature:
    def fit(self, s, y):
        s = np.asarray(s, dtype=np.float64)
        res = minimize_scalar(lambda t: nll(y, 1 / (1 + np.exp(-s / t))), bounds=(0.05, 20.0), method="bounded")
        self.t = float(res.x)
        return self

    def predict(self, s):
        return _clip(1 / (1 + np.exp(-np.asarray(s, dtype=np.float64) / self.t)))


class Isotonic:
    def fit(self, s, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(np.asarray(s, dtype=np.float64), y)
        return self

    def predict(self, s):
        return _clip(self.m.predict(np.asarray(s, dtype=np.float64)))


SCALAR = {"ps": Platt, "ts": Temperature, "iso": Isotonic}


class _Imputer:
    """Column-mean imputation of missing evidence (e.g. responses without a valid step judgment)."""

    def fit(self, X):
        self.mu = np.nanmean(X, axis=0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        return self

    def transform(self, X):
        X = np.array(X, dtype=np.float64, copy=True)
        idx = np.where(~np.isfinite(X))
        X[idx] = np.take(self.mu, idx[1])
        return X


class LogReg:
    """Standardized L2 logistic regression on an arbitrary feature matrix."""

    def __init__(self, C: float = 0.25):
        self.C = C

    def fit(self, X, y):
        self.imp = _Imputer().fit(X)
        Xi = self.imp.transform(X)
        self.sc = StandardScaler().fit(Xi)
        self.m = LogisticRegression(C=self.C, max_iter=5000).fit(self.sc.transform(Xi), y)
        return self

    def predict(self, X):
        return _clip(self.m.predict_proba(self.sc.transform(self.imp.transform(X)))[:, 1])


def select_base(s, y, folds: int = 5, seed: int = SEED) -> str:
    """Scalar calibrator with the lowest cross-validated NLL."""
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    scores = {name: float(np.mean([nll(y[te], cls().fit(s[tr], y[tr]).predict(s[te])) for tr, te in skf.split(s, y)])) for name, cls in SCALAR.items()}
    return min(scores, key=scores.get)


class BinMixCalibrator:
    def __init__(self, C: float = 0.25, grid: int = 21, final: str = "iso"):
        self.C, self.grid, self.final = C, grid, final

    def fit(self, s, U, y):
        s, y = np.asarray(s, dtype=np.float64), np.asarray(y)
        X = np.column_stack([s, U])
        self.base_name = select_base(s, y)
        base_cls = SCALAR[self.base_name]
        self.base = base_cls().fit(s, y)
        self.re = LogReg(self.C).fit(X, y)
        # Five-fold out-of-fold base and corrected predictions fit the bin weights and the final map.
        p_base = out_of_fold(lambda tr, te: base_cls().fit(s[tr], y[tr]).predict(s[te]), len(y), y)
        p_re = out_of_fold(lambda tr, te: LogReg(self.C).fit(X[tr], y[tr]).predict(X[te]), len(y), y)
        n_bins = 3 if len(y) >= 3000 else 2
        self.edges = np.unique(np.quantile(p_re, np.linspace(0, 1, n_bins + 1)[1:-1]))
        bins = np.digitize(p_re, self.edges)
        self.alphas, mixed = [], np.zeros_like(p_re)
        for b in range(len(self.edges) + 1):
            m = bins == b
            if not m.any():
                self.alphas.append(0.0)
                continue
            a = min((nll(y[m], a * p_re[m] + (1 - a) * p_base[m]), a) for a in np.linspace(0, 1, self.grid))[1]
            self.alphas.append(float(a))
            mixed[m] = a * p_re[m] + (1 - a) * p_base[m]
        self.map = Isotonic().fit(mixed, y) if self.final == "iso" else Platt().fit(_logit(mixed), y)
        return self

    def predict(self, s, U):
        s = np.asarray(s, dtype=np.float64)
        p_base, p_re = self.base.predict(s), self.re.predict(np.column_stack([s, U]))
        a = np.asarray(self.alphas)[np.digitize(p_re, self.edges)]
        mixed = a * p_re + (1 - a) * p_base
        return self.map.predict(mixed if self.final == "iso" else _logit(mixed))


class CrossFitGBM:
    """Shallow gradient boosting on [s; evidence]; the final isotonic map is fit on out-of-fold predictions."""

    @staticmethod
    def _gbm():
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0, min_samples_leaf=40, random_state=SEED)

    def fit(self, X, y):
        self.imp = _Imputer().fit(X)
        Xi = self.imp.transform(X)
        oof = out_of_fold(lambda tr, te: self._gbm().fit(Xi[tr], y[tr]).predict_proba(Xi[te])[:, 1], len(y), y)
        self.m = self._gbm().fit(Xi, y)
        self.iso = Isotonic().fit(oof, y)
        return self

    def predict(self, X):
        return self.iso.predict(self.m.predict_proba(self.imp.transform(X))[:, 1])


class CVSelectedCalibrator:
    """Capacity chosen by inner cross-validated log-loss on the fitting split (see module docstring)."""

    CANDIDATES = ("iso_s", "lr_c0.01", "binmix_c0.05_platt", "binmix_c0.05", "binmix_c0.25", "gbmcf_iso")

    @staticmethod
    def _fit_one(name, s, U, y):
        if name == "iso_s":
            return Isotonic().fit(s, y)
        if name == "lr_c0.01":
            return LogReg(C=0.01).fit(np.column_stack([s, U]), y)
        if name == "gbmcf_iso":
            return CrossFitGBM().fit(np.column_stack([s, U]), y)
        C = float(name.split("_c")[1].split("_")[0])  # binmix_c<C>[_platt]
        return BinMixCalibrator(C=C, final="platt" if name.endswith("platt") else "iso").fit(s, U, y)

    @staticmethod
    def _predict_one(name, m, s, U):
        if name == "iso_s":
            return m.predict(s)
        if name.startswith("binmix"):
            return m.predict(s, U)
        return m.predict(np.column_stack([s, U]))

    def fit(self, s, U, y, folds: int = 5, seed: int = SEED):
        s, y = np.asarray(s, dtype=np.float64), np.asarray(y)
        losses = {}
        for name in self.CANDIDATES:
            oof = np.zeros(len(y))
            for tr, te in StratifiedKFold(_n_folds(y, folds), shuffle=True, random_state=seed).split(s.reshape(-1, 1), y):
                oof[te] = self._predict_one(name, self._fit_one(name, s[tr], U[tr], y[tr]), s[te], U[te])
            losses[name] = nll(y, oof)
        self.choice = min(losses, key=losses.get)
        self.inner_losses = losses
        self.model = self._fit_one(self.choice, s, U, y)
        return self

    def predict(self, s, U):
        return _clip(self._predict_one(self.choice, self.model, np.asarray(s, dtype=np.float64), U))


class ImitateUQCalibrator(CVSelectedCalibrator):
    """Calibrator whose inner cross-validation also selects the evidence set: besides the candidates on the full evidence,
    a compact logistic regression on the score and the columns ``small_cols`` of U (second-probe score, imitation
    outputs, judge output). On small validation splits, the compact model often has the lower cross-validated log-loss."""

    CANDIDATES = CVSelectedCalibrator.CANDIDATES + ("small_lr",)

    def __init__(self, small_cols=()):
        self.small_cols = list(small_cols)

    def _fit_one(self, name, s, U, y):
        if name == "small_lr":
            return LogReg(C=1.0).fit(np.column_stack([s, U[:, self.small_cols]]), y)
        return CVSelectedCalibrator._fit_one(name, s, U, y)

    def _predict_one(self, name, m, s, U):
        if name == "small_lr":
            return m.predict(np.column_stack([s, U[:, self.small_cols]]))
        return CVSelectedCalibrator._predict_one(name, m, s, U)
