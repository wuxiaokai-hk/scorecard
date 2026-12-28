"""Load the SBA loans and keep only what a lender knew on the approval date."""
import glob
import os
import numpy as np
import pandas as pd

NUMERIC = ["amount", "guarantee_share", "employees", "jobs_created", "jobs_retained"]
CATEGORICAL = ["new_business", "franchise", "rural", "revolving", "low_doc", "sector"]
FEATURES = NUMERIC + CATEGORICAL

# Fields that must never enter the model, and why.
BANNED = {
    "Term": "overwritten after default: charged-off loans show months survived, not the contract",
    "DisbursementGross": "known only after approval",
    "DisbursementDate": "known only after approval",
    "BalanceGross": "known only after approval",
    "ChgOffDate": "the outcome", "ChgOffPrinGr": "the outcome", "MIS_Status": "the outcome",
    "Bank": "appears to show today's owner after mergers, not the lender at approval",
    "BankState": "same problem as Bank",
    "State": "may stand in for protected groups; left out by choice",
    "City": "same as State", "Zip": "same as State",
}


def parse_date(s):
    """Two-digit years: nothing here can be later than 2014, so 68 means 1968, not 2068."""
    d = pd.to_datetime(s, format="%d-%b-%y", errors="coerce")
    return d.where(d.dt.year <= 2014, d - pd.DateOffset(years=100))


def money(s):
    return pd.to_numeric(s.str.replace(r"[$, ]", "", regex=True), errors="coerce")


def prepare(raw, window=36):
    d = raw[raw.MIS_Status.notna()].copy()
    out = pd.DataFrame(index=d.index)
    out["approved"] = parse_date(d.ApprovalDate)
    out["fy"] = pd.to_numeric(d.ApprovalFY.str[:4])
    out["amount"] = money(d.GrAppv)
    out["guarantee_share"] = (money(d.SBA_Appv) / out.amount).clip(0, 1)
    out["employees"] = pd.to_numeric(d.NoEmp).clip(upper=500)
    out["jobs_created"] = pd.to_numeric(d.CreateJob).clip(upper=500)
    out["jobs_retained"] = pd.to_numeric(d.RetainedJob).clip(upper=500)
    out["new_business"] = np.where(d.NewExist == "2", "new", "existing")
    out["franchise"] = np.where(d.FranchiseCode.isin(["0", "1"]), "no", "yes")
    # Undefined codes are not given their own group: their bad rates differ in ways that look
    # like records edited later, which would be another leak.
    out["rural"] = np.where(d.UrbanRural == "2", "rural", "urban or undefined")
    out["revolving"] = np.where(d.RevLineCr == "Y", "yes", "no or undefined")
    out["low_doc"] = np.where(d.LowDoc == "Y", "yes", "no")
    out["sector"] = d.NAICS.str[:2].where(d.NAICS != "0", "missing")
    # Contractors (238) and services to buildings such as cleaning and landscaping (5617)
    out["home_service"] = d.NAICS.str[:3].eq("238") | d.NAICS.str[:4].eq("5617")
    charged = parse_date(d.ChgOffDate).where(d.MIS_Status == "CHGOFF")
    out["months_to_chargeoff"] = (charged - out.approved).dt.days / 30.4375
    out["months_any_chargeoff"] = (parse_date(d.ChgOffDate) - out.approved).dt.days / 30.4375
    out["bad"] = (out.months_to_chargeoff <= window).astype(int)
    out["ever_bad"] = (d.MIS_Status == "CHGOFF").astype(int)
    out["charged_off"] = money(d.ChgOffPrinGr)
    out["leaky_term"] = pd.to_numeric(d.Term)          # used only in the leakage demonstration
    return out[out.amount > 0].reset_index(drop=True)


def load(cfg):
    files = sorted(glob.glob(os.path.join(cfg["data_dir"], "w06-SBAnational0*.csv")))
    if len(files) != 9:
        raise FileNotFoundError("Expected 9 data files. Run: python tools/get_data.py")
    raw = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    return prepare(raw, cfg["window_months"])


def split(d, year, first_cohort, window=36):
    """Train only on loans whose whole outcome window had ended when `year` began (1 October before)."""
    last = year - 1 - int(np.ceil(window / 12))
    return d[d.fy.between(first_cohort, last)], d[d.fy == year]


def loan_years(d, year, first_cohort, years=3):
    """One row per loan per completed year of life, using everything known when `year` began.

    A loan approved 14 months ago has finished one year, so it already teaches us about first-year risk. This lets the
    model learn from the newest loans instead of waiting 36 months for each one. `bad` = charged off during that year.
    `ago` = months between the end of that year of life and the scoring date.
    """
    now = pd.Timestamp(year - 1, 10, 1)
    s = d[(d.fy >= first_cohort) & (d.approved < now)]
    known = ((now - s.approved).dt.days / 30.4375).to_numpy()
    m = s.months_to_chargeoff.fillna(np.inf).to_numpy()
    out = []
    for k in range(years):
        i = (known >= 12 * (k + 1)) & (m > 12 * k)
        out.append(s[i].assign(age=k, bad=(m[i] <= 12 * (k + 1)).astype(int), ago=known[i] - 12 * (k + 1)))
    return pd.concat(out, ignore_index=True)
