"""Ranking, calibration, stability, the approval decision and expected credit loss."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from .data import NUMERIC, CATEGORICAL


class Boosting:
    """The challenger: same inputs, free to find curves and interactions."""
    def __init__(self, cfg, extra=()):
        self.cols = NUMERIC + CATEGORICAL + list(extra)
        self.m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                                l2_regularization=1.0, categorical_features="from_dtype",
                                                early_stopping=False, random_state=cfg["seed"])

    def _x(self, d):
        x = d[self.cols].copy()
        for c in CATEGORICAL:
            x[c] = pd.Categorical(x[c], categories=self.cats[c])
        return x

    def fit(self, d):
        self.cats = {c: sorted(d[c].unique()) for c in CATEGORICAL}
        self.m.fit(self._x(d), d.bad)
        return self

    def predict(self, d):
        return self.m.predict_proba(self._x(d))[:, 1]


def ranking(y, p):
    f, t, _ = roc_curve(y, p)
    a = roc_auc_score(y, p)
    return {"auc": a, "gini": 2 * a - 1, "ks": (t - f).max()}


def auc_interval(y, p, seed=0, n=200):
    r, y, p = np.random.default_rng(seed), np.asarray(y), np.asarray(p)
    a = [roc_auc_score(y[i], p[i]) for i in (r.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(a, [2.5, 97.5])


def psi(train, test, bins=10):
    e = np.quantile(train, np.linspace(0, 1, bins + 1)[1:-1])
    a = np.bincount(np.searchsorted(e, train), minlength=bins) / len(train) + 1e-6
    b = np.bincount(np.searchsorted(e, test), minlength=bins) / len(test) + 1e-6
    return float(((b - a) * np.log(b / a)).sum())


def timing(train, window):
    """Among training loans that went bad, the share already charged off at each age."""
    m = np.sort(train.loc[train.bad == 1, "months_to_chargeoff"].to_numpy())
    return lambda age: np.searchsorted(m, np.clip(age, 0, window), side="right") / len(m)


def actual_vs_expected(d, model, train, year, cfg):
    """Charge-offs seen in the 12 months before scoring, divided by what the model expected in those months.

    Uses only events dated before 1 October of year-1, the day the test year begins.
    """
    now = pd.Timestamp(year - 1, 10, 1)
    r = d[(d.fy >= cfg["first_cohort"]) & (d.approved < now)]
    end = (now - r.approved).dt.days / 30.4375
    start = end - 12
    r, end, start = r[start < cfg["window_months"]], end[start < cfg["window_months"]], start[start < cfg["window_months"]]
    F = timing(train, cfg["window_months"])
    expected = (model.predict(r) * (F(end) - F(start))).sum()
    m = r.months_to_chargeoff
    actual = ((m <= end) & (m > start) & (m <= cfg["window_months"])).sum()
    return actual / expected


def rescale(p, k):
    """Multiply the odds, which keeps the ranking and keeps PD below 1."""
    o = p / (1 - p) * k
    return o / (1 + o)


def severity(train):
    b = train[train.bad == 1]
    return float((b.charged_off.sum() / b.amount.sum()).clip(0, 1))


def break_even(margin, lgd):
    """Approve while (1 - PD) * margin > PD * LGD."""
    return margin / (margin + lgd)


def profit(t, approve, margin):
    a = t[approve]
    return float((a.amount * margin * (1 - a.bad)).sum() - (a.charged_off * a.bad).sum())


def development(d, year, ages=(24, 36, 48, 60, 72, 84)):
    """Chain ladder: how cumulative charge-offs grow with age, from cohorts old enough by the scoring date."""
    out = {}
    for a, b in zip(ages[:-1], ages[1:]):
        c = d[d.fy.between(1997, year - 1 - b // 12)]
        out[b] = (c.months_to_chargeoff <= b).sum() / (c.months_to_chargeoff <= a).sum()
    return out


def ecl(t, pd36, lgd, d, year):
    """12-month and lifetime expected loss at approval, before discounting.

    A default in the first 12 months is assumed to be charged off 12 months later, so 12-month PD is read from
    24-month charge-offs, and lifetime PD from charge-offs to 84 months.
    """
    f = development(d, year)
    life = np.minimum(pd36 * f[48] * f[60] * f[72] * f[84], 1)
    one = pd36 / f[36]
    e = t.amount.to_numpy() * lgd
    own = 1 - t.guarantee_share.to_numpy()
    return {"factors": f, "pd12": float(one.mean()), "pd_life": float(life.mean()), "ecl12": float((one * e).sum()),
            "ecl_life": float((life * e).sum()), "ecl12_own": float((one * e * own).sum()),
            "ecl_life_own": float((life * e * own).sum()), "amount": float(t.amount.sum())}
