"""A points scorecard: group each variable, turn groups into weight of evidence (WOE), fit a logistic model."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from .data import NUMERIC, CATEGORICAL


def woe_table(group, y):
    t = pd.DataFrame({"g": group, "y": y}).groupby("g", observed=True).y.agg(["size", "sum"])
    t.columns = ["loans", "bads"]
    b, g = t.bads + 0.5, t.loans - t.bads + 0.5
    pb, pg = b / t.bads.sum(), g / (t.loans - t.bads).sum()
    t["bad_rate"], t["woe"] = t.bads / t.loans, np.log(pg / pb)      # high WOE = safer
    t["iv"] = (pg - pb) * t.woe
    return t


def numeric_edges(x, y, min_share):
    """Start with up to 10 equal-size bins, then merge neighbours until risk moves in one direction."""
    e = np.unique(np.quantile(x, np.linspace(0, 1, 11)[1:-1]))
    up = np.corrcoef(pd.Series(x).rank(), y)[0, 1] >= 0
    while len(e):
        k = np.searchsorted(e, x, side="left")
        n = np.bincount(k, minlength=len(e) + 1)
        r = np.bincount(k, weights=y, minlength=len(e) + 1) / np.maximum(n, 1)
        step = np.diff(r) if up else -np.diff(r)
        if n.min() < min_share * len(x):
            i = int(n.argmin()); e = np.delete(e, min(i, len(e) - 1))
        elif (step <= 0).any():
            e = np.delete(e, int(step.argmin()))
        else:
            break
    return e


class Scorecard:
    def __init__(self, cfg):
        self.cfg = cfg

    def _group(self, d, v):
        if v in NUMERIC:
            e = self.edges[v]
            return pd.Series(np.searchsorted(e, d[v].to_numpy(), side="left"), index=d.index)
        return d[v].where(d[v].isin(self.levels[v]), "other")

    def _woe(self, d):
        return pd.DataFrame({v: self._group(d, v).map(self.tables[v].woe).fillna(0.0) for v in self.vars})

    def fit(self, d):
        y = d.bad.to_numpy()
        self.edges, self.levels, self.tables = {}, {}, {}
        for v in NUMERIC:
            self.edges[v] = numeric_edges(d[v].to_numpy(), y, self.cfg["min_bin_share"])
        self.by_age = "age" in d                      # loan-year data: age is a control, not a borrower fact
        cats = CATEGORICAL + ["age"] * self.by_age
        for v in cats:
            n = d[v].value_counts(normalize=True)
            self.levels[v] = list(n[n >= 0.02].index)
        for v in NUMERIC + cats:
            self.tables[v] = woe_table(self._group(d, v), y)
        self.iv = pd.Series({v: t.iv.sum() for v, t in self.tables.items()}).sort_values(ascending=False)
        self.vars = [v for v in self.iv.index if self.iv[v] >= self.cfg["min_iv"]]
        while True:                                   # a positive sign would contradict the data in its own table
            self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(self._woe(d), y)
            bad = [v for v, b in zip(self.vars, self.lr.coef_[0]) if b >= 0]
            if not bad:
                return self
            self.vars.remove(min(bad, key=lambda v: self.iv[v]))

    def predict(self, d):
        """PD for one row: one year of life if trained on loan-years, else the whole window."""
        return self.lr.predict_proba(self._woe(d))[:, 1]

    def points(self):
        """Points per group. Each `pdo` points doubles the odds of being good."""
        p = self.cfg["points"]
        f = p["pdo"] / np.log(2)
        base = p["base_score"] - f * np.log(p["base_odds"]) - f * self.lr.intercept_[0]
        rows, n = [], len([v for v in self.vars if v != "age"])
        for v, b in zip(self.vars, self.lr.coef_[0]):
            if v == "age":
                continue
            for g, r in self.tables[v].iterrows():
                name = g
                if v in NUMERIC:
                    e = self.edges[v]
                    lo = None if g == 0 else e[g - 1]
                    hi = None if g == len(e) else e[g]
                    s = lambda z: f"{z:,.2f}" if v == "guarantee_share" else f"{z:,.0f}"
                    name = "all" if lo is None and hi is None else (f"up to {s(hi)}" if lo is None else
                           f"above {s(lo)}" if hi is None else f"{s(lo)} to {s(hi)}")
                rows.append([v, name, int(r.loans), r.bad_rate, -f * b * r.woe + base / n])
        return pd.DataFrame(rows, columns=["variable", "group", "loans", "bad_rate", "points"])

    def score(self, d):
        """Sum of the points. Age is left out, so every applicant is scored on the same basis."""
        t = self.points()
        out = np.zeros(len(d))
        for v in [v for v in self.vars if v != "age"]:
            pts = dict(zip(self.tables[v].index, t[t.variable == v].points))
            out += self._group(d, v).map(pts).fillna(t.points[t.variable == v].mean()).to_numpy(float)
        return out
