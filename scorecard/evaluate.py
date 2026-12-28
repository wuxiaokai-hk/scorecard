"""Ranking, calibration, stability, the approval decision and expected credit loss."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from .data import NUMERIC, CATEGORICAL


class Boosting:
    """The challenger: same inputs, free to find curves and interactions."""
    def __init__(self, cfg, extra=()):
        self.extra = list(extra)
        self.m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                                l2_regularization=1.0, categorical_features="from_dtype",
                                                early_stopping=False, random_state=cfg["seed"])

    def _x(self, d):
        x = d[self.cols].copy()
        for c in CATEGORICAL:
            x[c] = pd.Categorical(x[c], categories=self.cats[c])
        return x

    def fit(self, d):
        self.cols = NUMERIC + CATEGORICAL + self.extra + ["age"] * ("age" in d)
        self.cats = {c: sorted(d[c].unique()) for c in CATEGORICAL}
        self.m.fit(self._x(d), d.bad)
        return self

    def predict(self, d):
        return self.m.predict_proba(self._x(d))[:, 1]


class FixedDirections(Boosting):
    """Boosting that may not learn a rule we could not defend: a bigger business never scores as riskier than a smaller one."""
    RULES = {"amount": -1, "employees": -1, "jobs_created": -1, "jobs_retained": -1}     # -1: more never raises risk

    def __init__(self, cfg):
        super().__init__(cfg)
        self.m.set_params(monotonic_cst=self.RULES)


class Explainable(Boosting):
    """Explainable boosting machine: one curve per variable plus five pairs, added up, so every score can be broken down."""
    def __init__(self, cfg):
        from interpret.glassbox import ExplainableBoostingClassifier
        self.extra, self.seed, self.make = [], cfg["seed"], ExplainableBoostingClassifier

    def _x(self, d):
        return d[self.cols].astype({c: str for c in CATEGORICAL + ["age"]})

    def fit(self, d):
        self.cols = NUMERIC + CATEGORICAL + ["age"]
        self.m = self.make(interactions=5, outer_bags=4, max_rounds=2000, n_jobs=-2, random_state=self.seed,
                           feature_types=["continuous"] * len(NUMERIC) + ["nominal"] * (len(CATEGORICAL) + 1))
        self.m.fit(self._x(d), d.bad)
        return self

    def curve(self, name):
        """Effect of one number on the log-odds of failing, by range."""
        g = self.m.explain_global().data(self.cols.index(name))
        return [float(v) for v in g["names"]], [float(v) for v in g["scores"]]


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


def by_age(model, d, years=3):
    """Yearly PDs for new loans: a table with one column per year of life."""
    return np.column_stack([model.predict(d.assign(age=k)) for k in range(years)])


def cumulative(h):
    """Chance of failing in any of the years, given the chance in each."""
    return 1 - np.prod(1 - h, axis=1)


def actual_vs_expected(rows, model, recent=12):
    """Charge-offs in loan-years that ended in the last 12 months, divided by the number the model expected."""
    r = rows[rows.ago < recent]
    return float(r.bad.sum() / model.predict(r).sum())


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


def scenarios(rates, year):
    """How much worse could losses get? Set by a fixed rule from Federal Reserve data known at the scoring date.

    rates: US bank charge-off rate on business loans, by quarter. The April-June figure is the last one used, because
    the October date comes before the July-September figure is published.
      baseline  losses stay as they are now
      downturn  losses return to their average since 1985
      severe    losses return to their worst four quarters since 1985
    """
    r = rates[rates.index <= pd.Timestamp(year - 1, 4, 1)]
    now, avg, worst = r.iloc[-4:].mean(), r.mean(), r.rolling(4).mean().max()
    return {"baseline": 1.0, "downturn": max(avg / now, 1.0), "severe": max(worst / now, 1.0)}


def later_years(d, year, years=7, window=3):
    """How losses in years 4-7 compare with years 1-3: total yearly rates over the latest three fiscal years.

    All ages are read from the same calendar period, so a rising trend is not mistaken for ageing.
    """
    fy = d.approved.dt.year + (d.approved.dt.month >= 10)
    end = d.approved + pd.to_timedelta(d.months_to_chargeoff * 30.4375, unit="D")
    cfy = end.dt.year + (end.dt.month >= 10)
    n = fy.value_counts()
    rate = [sum(((fy == t - k) & (cfy == t)).sum() for t in range(year - window, year)) /
            sum(n.get(t - k, 0) for t in range(year - window, year)) for k in range(years)]
    return sum(rate) / sum(rate[:3])


def lifetime(pd36, base36, growth):
    """The scenario lasts three years; after that, losses go back to the baseline pace."""
    return 1 - (1 - pd36) * (1 - base36) ** (growth - 1)


def ecl(t, p, lgd):
    """PD x loss rate x amount, before discounting. Also after the SBA guarantee."""
    e = p * lgd * t.amount.to_numpy()
    return float(e.sum()), float((e * (1 - t.guarantee_share.to_numpy())).sum())


def worst_dollars(t, p, share=0.2):
    """Take the riskiest loans until they hold `share` of the dollars. Returns their share of dollar losses and of loans."""
    o = np.argsort(-p)
    a, loss = t.amount.to_numpy()[o], (t.charged_off * t.bad).to_numpy()[o]
    top = np.cumsum(a) <= share * a.sum()
    return float(loss[top].sum() / loss.sum()), float(top.mean())
