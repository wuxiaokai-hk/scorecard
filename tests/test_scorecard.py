import numpy as np
import pandas as pd
import pytest
from scorecard import evaluate as E
from scorecard.data import BANNED, FEATURES, parse_date, prepare, split
from scorecard.woe import Scorecard, numeric_edges

CFG = {"min_bin_share": .05, "min_iv": .01, "points": {"base_score": 600, "base_odds": 50, "pdo": 20},
       "seed": 0, "first_cohort": 2001, "window_months": 36, "margin": .1}


def raw(**k):
    r = dict(MIS_Status="P I F", ApprovalDate="1-Mar-05", ApprovalFY="2005", GrAppv="$100,000.00 ", SBA_Appv="$50,000.00 ",
             NoEmp="4", CreateJob="0", RetainedJob="1", NewExist="1", FranchiseCode="1", UrbanRural="1", RevLineCr="T",
             LowDoc="N", NAICS="238220", ChgOffDate=np.nan, ChgOffPrinGr="$0.00 ", Term="84")
    return {**r, **k}


@pytest.fixture
def loans():
    r = np.random.default_rng(1)
    n = 6000
    amt, emp = r.lognormal(11, 1, n), r.integers(1, 40, n)
    p = 1 / (1 + np.exp(.9 * (np.log(amt) - 11) + 2))
    return pd.DataFrame({"amount": amt, "employees": emp, "guarantee_share": r.choice([.5, .75], n), "jobs_created": 0,
                         "jobs_retained": 0, "new_business": "existing", "franchise": "no", "rural": "rural",
                         "revolving": "yes", "low_doc": "no", "sector": r.choice(["23", "44"], n),
                         "bad": (r.random(n) < p).astype(int)})


def test_dates_after_2014_are_last_century():
    assert parse_date(pd.Series(["1-Jan-68", "1-Jan-05"])).dt.year.tolist() == [1968, 2005]


def test_label_uses_the_36_month_window():
    c = dict(MIS_Status="CHGOFF", ChgOffPrinGr="$9.00 ")
    d = prepare(pd.DataFrame([raw(), raw(**c, ChgOffDate="1-Feb-08"), raw(**c, ChgOffDate="1-Jun-08")]))
    assert d.bad.tolist() == [0, 1, 0] and d.ever_bad.tolist() == [0, 1, 1]
    assert d.home_service.all() and d.guarantee_share.tolist() == [.5] * 3


def test_no_banned_field_is_a_feature():
    assert not {b.lower() for b in BANNED} & set(FEATURES) and "leaky_term" not in FEATURES


@pytest.mark.parametrize("year", [2005, 2006, 2007, 2008])
def test_training_outcomes_were_known_when_the_test_year_began(year):
    d = pd.DataFrame({"fy": range(1995, 2011)})
    tr, te = split(d, year, 2001)
    end_of_window = pd.Timestamp(int(tr.fy.max()), 9, 30) + pd.DateOffset(months=36)
    assert end_of_window < pd.Timestamp(year - 1, 10, 1) and te.fy.tolist() == [year]


def test_bins_move_in_one_direction(loans):
    x, y = loans.amount.to_numpy(), loans.bad.to_numpy()
    k = np.searchsorted(numeric_edges(x, y, .05), x)
    assert (np.diff([y[k == i].mean() for i in range(k.max() + 1)]) < 0).all()


def test_points_add_up_to_the_score_and_higher_is_safer(loans):
    m = Scorecard(CFG).fit(loans)
    p = m.predict(loans)
    s = m.score(loans)
    assert np.corrcoef(s, p)[0, 1] < 0
    t = m.points()
    first = 0
    for v in m.vars:
        rows = t[t.variable == v].reset_index(drop=True)
        g = m._group(loans, v).iloc[0]
        first += rows.points[list(m.tables[v].index).index(g)]
    assert first == pytest.approx(s[0])
    assert p.mean() == pytest.approx(loans.bad.mean(), abs=1e-3)


def test_break_even_matches_hand_calculation():
    c = E.break_even(.06, .60)
    assert c == pytest.approx(600 / 6600) and (1 - c) * 600 == pytest.approx(c * 6000)


def test_rescale_multiplies_odds_and_keeps_order():
    q = E.rescale(np.array([.1, .5]), 3)
    assert q.tolist() == pytest.approx([.25, .75])


def test_same_population_has_no_drift():
    x = np.random.default_rng(0).normal(size=5000)
    assert E.psi(x, x) < 1e-6 < .25 < E.psi(x, x + 1)


def test_chain_ladder_ignores_events_after_the_scoring_date():
    base = pd.DataFrame({"fy": [1999] * 4 + [2007] * 2, "months_to_chargeoff": [20, 30, 40, 70, 10, 30.]})
    changed = base.assign(months_to_chargeoff=[20, 30, 40, 70, 10, 11.])
    assert E.development(base, 2008) == E.development(changed, 2008)
