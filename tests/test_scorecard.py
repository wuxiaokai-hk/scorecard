import numpy as np
import pandas as pd
import pytest
from scorecard import evaluate as E
from scorecard.data import BANNED, FEATURES, parse_date, loan_years, prepare, split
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


def history():
    return pd.DataFrame({"fy": [2004, 2005, 2006], "approved": pd.to_datetime(["2003-11-01", "2005-06-01", "2006-06-01"]),
                         "months_to_chargeoff": [20.0, np.nan, np.nan]})


def test_loan_years_use_only_completed_years():
    r = loan_years(history(), 2007, 2001)             # scored on 1 October 2006
    # loan 1 finishes year 1 and fails in year 2; loan 2 has finished one year; loan 3 has finished none
    assert list(zip(r.fy, r.age, r.bad)) == [(2004, 0, 0), (2005, 0, 0), (2004, 1, 1)]
    assert (r.ago >= 0).all()


def test_a_failure_after_the_scoring_date_is_not_visible():
    late = history().assign(months_to_chargeoff=[20.0, 17.0, 5.0])     # both happen after 1 October 2006
    pd.testing.assert_series_equal(loan_years(late, 2007, 2001).bad, loan_years(history(), 2007, 2001).bad)


def test_cumulative_pd():
    assert E.cumulative(np.array([[.1, .2, 0]]))[0] == pytest.approx(.28)


def test_scenarios_ignore_later_figures_and_are_ordered():
    q = pd.date_range("1985-01-01", "2011-10-01", freq="QS")
    r = pd.Series(np.where(q < "1992", 2.0, .5), index=q)
    s = E.scenarios(r, 2007)
    assert s["baseline"] == 1 < s["downturn"] < s["severe"] == pytest.approx(4)
    assert E.scenarios(r.where(q <= "2006-04-01", 99.0), 2007) == s


def test_worst_dollars():
    t = pd.DataFrame({"amount": [20.0, 80.0], "charged_off": [10.0, 30.0], "bad": [1, 1]})
    assert E.worst_dollars(t, np.array([.9, .1])) == (.25, .5)


def test_fixed_directions_never_rate_a_bigger_loan_as_riskier(loans):
    m = E.FixedDirections(CFG).fit(loans)
    one = pd.concat([loans.iloc[[0]]] * 50, ignore_index=True).assign(amount=np.geomspace(5e3, 2e6, 50))
    assert (np.diff(m.predict(one)) <= 1e-12).all()


def test_explainable_scores_are_the_sum_of_their_parts(loans):
    pytest.importorskip("interpret")
    d = loans.assign(age=0)
    m = E.Explainable(CFG).fit(d)
    parts = m.m.eval_terms(m._x(d.head(20))).sum(axis=1) + m.m.intercept_[0]
    assert 1 / (1 + np.exp(-parts)) == pytest.approx(m.predict(d.head(20)))
