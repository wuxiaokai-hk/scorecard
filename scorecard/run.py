"""Run everything and save the numbers used by the report."""
import json
import os
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from . import evaluate as E
from .data import load, split
from .woe import Scorecard


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    d = load(cfg)
    W = cfg["window_months"]
    R = {"loans": len(d), "years": {}}
    for y in cfg["test_years"]:
        tr, te = split(d, y, cfg["first_cohort"], W)
        sc, gb = Scorecard(cfg).fit(tr), E.Boosting(cfg).fit(tr)
        p, q = sc.predict(te), gb.predict(te)
        k = E.actual_vs_expected(d, sc, tr, y, cfg)
        pr = E.rescale(p, k)
        lgd = E.severity(tr)
        cut = E.break_even(cfg["margin"], lgd)
        hs = te.home_service.to_numpy()
        order = np.argsort(p)
        keep80 = np.zeros(len(te), bool); keep80[order[:int(.8 * len(te))]] = True
        amt_bad = te.charged_off * te.bad
        r = {"train": [int(tr.fy.min()), int(tr.fy.max())], "n_train": len(tr), "bads_train": int(tr.bad.sum()),
             "n": len(te), "bads": int(te.bad.sum()), "actual": float(te.bad.mean()), "train_rate": float(tr.bad.mean()),
             "scorecard": E.ranking(te.bad, p), "ci": list(E.auc_interval(te.bad, p)), "boosting": E.ranking(te.bad, q),
             "auc_train": float(roc_auc_score(tr.bad, sc.predict(tr))),
             "predicted": float(p.mean()), "ae": float(k), "recalibrated": float(pr.mean()),
             "psi": E.psi(sc.score(tr), sc.score(te)), "vars": sc.vars,
             "home": {"n": int(hs.sum()), "bads": int(te.bad[hs].sum()), "actual": float(te.bad[hs].mean()),
                      "auc": float(roc_auc_score(te.bad[hs], p[hs])), "ci": list(E.auc_interval(te.bad[hs], p[hs])),
                      "predicted": float(p[hs].mean()), "recalibrated": float(pr[hs].mean())},
             "lgd_train": lgd, "lgd_actual": E.severity(te), "cut": cut,
             "riskiest20": {"bads": float(te.bad[~keep80].sum() / te.bad.sum()), "loss": float(amt_bad[~keep80].sum() / amt_bad.sum()),
                            "amount": float(te.amount[~keep80].sum() / te.amount.sum())},
             "decision": {n: {"approved": float(a.mean()), "profit": E.profit(te, a, cfg["margin"])} for n, a in
                          {"approve all": np.ones(len(te), bool), "original PD": p < cut, "recalibrated PD": pr < cut}.items()},
             "ecl": E.ecl(te, pr, lgd, d, y)}
        m = te.months_to_chargeoff
        r["ecl"].update(actual24=float((m <= 24).mean()), actual84=float((m <= 84).mean()))
        # Second check: count loans marked paid that also carry a charge-off date in the window
        alt = (te.bad == 1) | (te.months_any_chargeoff <= W)
        r["alt_label"] = {"rate": float(alt.mean()), "auc": float(roc_auc_score(alt, p))}
        r["margin_test"] = {str(g): {n: E.profit(te, v < E.break_even(g, lgd), g) - E.profit(te, np.ones(len(te), bool), g)
                                     for n, v in (("original PD", p), ("recalibrated PD", pr))} for g in (.05, .10, .15)}
        dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
        r["deciles"] = pd.DataFrame({"g": dec, "a": te.bad.to_numpy(), "p": p, "r": pr}).groupby("g").mean().round(5).to_dict("list")
        # The trap: what happens if the overwritten Term field is allowed in
        lk = E.Boosting(cfg, ["leaky_term"]).fit(tr)
        r["leaky_auc"] = float(roc_auc_score(te.bad, lk.predict(te)))
        R["years"][y] = r
        print(y, json.dumps({k: v for k, v in r.items() if k != "deciles"}, default=float))
    sc.points().to_csv("report/scorecard_points.csv", index=False, float_format="%.4f")
    R["iv"] = sc.iv.to_dict()
    m = d[(d.fy >= cfg["first_cohort"]) & (d.fy <= 2008)]
    R["term_multiple12"] = {"paid": float((m[m.ever_bad == 0].leaky_term % 12 == 0).mean()), "charged_off": float((m[m.ever_bad == 1].leaky_term % 12 == 0).mean())}
    # The textbook shortcut: random split, "ever charged off", Term allowed
    s = m.assign(bad=m.ever_bad)
    i = np.random.default_rng(cfg["seed"]).random(len(s)) < .7
    R["shortcut_auc"] = float(roc_auc_score(s.bad[~i], E.Boosting(cfg, ["leaky_term"]).fit(s[i]).predict(s[~i])))
    print({k: v for k, v in R.items() if k != "years"})
    json.dump(R, open("report/results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    os.makedirs("report", exist_ok=True)
    main()
