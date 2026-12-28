"""Run everything and save the numbers used by the report."""
import json
import os
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from . import evaluate as E
from .data import load, loan_years, split
from .woe import Scorecard


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    d = load(cfg)
    first, W = cfg["first_cohort"], cfg["scenario_weights"]
    rates = pd.read_csv("inputs/business_loan_chargeoff_rate.csv", index_col=0, parse_dates=True).rate
    R = {"loans": len(d), "years": {}}
    for y in cfg["test_years"]:
        rows, te = loan_years(d, y, first), d[d.fy == y].reset_index(drop=True)
        sc, gb = Scorecard(cfg).fit(rows), E.Boosting(cfg).fit(rows)
        h, hb = E.by_age(sc, te), E.by_age(gb, te)
        p, q = E.cumulative(h), E.cumulative(hb)
        k, mult, g = E.actual_vs_expected(rows, sc), E.scenarios(rates, y), E.later_years(d, y)
        pd36 = {s: E.cumulative(E.rescale(h, k * m)) for s, m in mult.items()}
        pd12 = {s: E.cumulative(E.rescale(h[:, :2], k * m)) for s, m in mult.items()}   # assumes a 12-month charge-off delay
        life = {s: E.lifetime(v, pd36["baseline"], g) for s, v in pd36.items()}
        mix = lambda v: sum(W[s] * v[s] for s in W)
        lgd = E.severity(rows)
        cut = E.break_even(cfg["margin"], lgd)
        every = np.ones(len(te), bool)
        hs, m = te.home_service.to_numpy(), te.months_to_chargeoff
        # The first version, kept for comparison: only loans with a finished 36-month window
        tr, _ = split(d, y, first, cfg["window_months"])
        v1 = Scorecard(cfg).fit(tr).predict(te)
        lk = E.Boosting(cfg, ["leaky_term"]).fit(rows)
        more = {}
        for name, M in (("fixed", E.FixedDirections), ("explainable", E.Explainable)):
            model = M(cfg).fit(rows)
            v = E.cumulative(E.by_age(model, te))
            more[name] = {"auc": E.ranking(te.bad, v)["auc"], "ci": list(E.auc_interval(te.bad, v)),
                          "home": E.ranking(te.bad[hs], v[hs])["auc"], "worst_dollars": E.worst_dollars(te, v)}
        R["curve"] = dict(zip(("edges", "effect"), model.curve("amount")))
        by_loans = np.argsort(-p)[:int(.2 * len(te))]
        mean = lambda v: {s: float(x.mean()) for s, x in v.items()}
        r = {"n": len(te), "bads": int(te.bad.sum()), "actual": float(te.bad.mean()), "loan_years": len(rows),
             "scorecard": E.ranking(te.bad, p), "ci": list(E.auc_interval(te.bad, p)), "boosting": E.ranking(te.bad, q),
             "more": more, "boosting_home": E.ranking(te.bad[hs], q[hs])["auc"],
             "v1": {"auc": E.ranking(te.bad, v1)["auc"], "pd": float(v1.mean()), "worst_dollars": E.worst_dollars(te, v1)},
             "home": {"n": int(hs.sum()), "auc": E.ranking(te.bad[hs], p[hs])["auc"], "ci": list(E.auc_interval(te.bad[hs], p[hs]))},
             "worst_dollars": E.worst_dollars(te, p), "worst_loans_bads": float(te.bad.iloc[by_loans].sum() / te.bad.sum()),
             "leaky_auc": float(roc_auc_score(te.bad, E.cumulative(E.by_age(lk, te)))),
             "ae": k, "multipliers": mult, "growth": g, "psi": E.psi(sc.score(rows[rows.age == 0]), sc.score(te)), "vars": sc.vars,
             "pd36": mean(pd36), "pd36_weighted": float(mix(pd36).mean()), "life": mean(life), "life_weighted": float(mix(life).mean()),
             "actual_life": float((m <= 84).mean()), "lgd": lgd, "cut": cut,
             "ecl12": E.ecl(te, mix(pd12), lgd), "ecl_life": {s: E.ecl(te, v, lgd) for s, v in life.items()},
             "ecl_life_weighted": E.ecl(te, mix(life), lgd), "actual_life_loss": float(te.charged_off[m <= 84].sum()),
             "profit_gain": {str(a): {n: E.profit(te, v < E.break_even(a, lgd), a) - E.profit(te, every, a)
                                      for n, v in (("baseline", pd36["baseline"]), ("weighted", mix(pd36)))} for a in (.05, .10, .15)},
             "approved_weighted": float((mix(pd36) < cut).mean())}
        R["years"][y] = r
        print(y, json.dumps(r, default=float))
    sc.points().to_csv("report/scorecard_points.csv", index=False, float_format="%.4f")
    m = d[(d.fy >= first) & (d.fy <= 2008)]
    R["term_multiple12"] = {n: float((m[m.ever_bad == b].leaky_term % 12 == 0).mean()) for n, b in (("paid", 0), ("charged_off", 1))}
    json.dump(R, open("report/results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    os.makedirs("report", exist_ok=True)
    main()
