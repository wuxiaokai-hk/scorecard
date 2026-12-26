# Small-business credit scorecard

A points scorecard that estimates the probability that a small-business loan is charged off within 36 months, built on
about 900,000 real US Small Business Administration (SBA) loans and tested on later years, including the 2008 crisis.

**Short answer:** facts known on the approval date rank risk only modestly (AUC about 0.60-0.64), and a model trained in
good years badly underestimated crisis losses. The project shows how to find that out before relying on a model.

[One-page summary](report/summary.pdf) | [Full report](report/report.html) (download and open) | [Scorecard points](report/scorecard_points.csv)

![AUC with and without the leaky field](report/leakage.png)

## Three things to take away

1. **Check when a field was written.** `Term` looks like the contract length, but it was overwritten when a loan failed.
   Letting it in lifts AUC from about 0.6 to 0.9.
2. **Good ranking and a correct PD level are different.** The ranking was modest but stable. The level was too low by up to six times.
3. **Count dollars as well as loans.** The riskiest fifth of 2007 loans held a quarter of the charge-offs but about 6% of the money lost.

## Results

Each test year uses only training loans whose full 36-month outcome was known when that year began.

<!--RANKING-->
| Approved in | Trained on | Loans tested | Scorecard AUC (95% range) | KS | Boosting AUC | Home-service AUC | AUC with leaky term |
|---|---|---|---|---|---|---|---|
| 2005 | 2001 | 76,958 | 0.635 (0.628-0.643) | 0.21 | 0.615 | 0.598 | 0.900 |
| 2006 | 2001-2002 | 75,756 | 0.597 (0.592-0.603) | 0.17 | 0.618 | 0.559 | 0.887 |
| 2007 | 2001-2003 | 71,649 | 0.603 (0.599-0.608) | 0.17 | 0.615 | 0.557 | 0.898 |
| 2008 | 2001-2004 | 39,458 | 0.639 (0.633-0.644) | 0.24 | 0.657 | 0.600 | 0.915 |
<!--/RANKING-->

Years are US fiscal years (October to September). "Home-service" means contractors and services to buildings, such as cleaning and landscaping.

<!--CALIBRATION-->
| Approved in | Predicted | Recalibrated | Actual | Actual / predicted | Score drift (PSI) |
|---|---|---|---|---|---|
| 2005 | 2.2% | 2.3% | 5.4% | 2.5x | 0.18 |
| 2006 | 2.2% | 2.8% | 9.9% | 4.6x | 0.45 |
| 2007 | 3.1% | 5.5% | 17.2% | 5.5x | 0.43 |
| 2008 | 3.5% | 4.3% | 21.1% | 6.0x | 0.22 |
<!--/CALIBRATION-->

"Recalibrated" multiplies the odds by actual / expected charge-offs in the 12 months before scoring.

### Expected credit loss (IFRS 9 style, before discounting)

<!--ECL-->
| Approved in | Predicted lifetime charge-offs (84 months) | Actual | 12-month ECL, $M | Lifetime ECL, $M | Lifetime ECL after SBA guarantee, $M |
|---|---|---|---|---|---|
| 2005 | 13.8% | 22.7% | 25 | 626 | 207 |
| 2006 | 11.9% | 32.7% | 25 | 379 | 143 |
| 2007 | 26.6% | 41.8% | 38 | 630 | 240 |
| 2008 | 24.6% | 41.2% | 20 | 350 | 125 |
<!--/ECL-->

## Run it

```bash
pip install -r requirements.txt
python tools/get_data.py       # about 210 MB
python -m scorecard.run        # about one minute
python -m scorecard.report     # charts, report, summary, tables above
python -m pytest -q
```

## Choices you can challenge

| Choice | Why | Where |
|---|---|---|
| Bad = charged off within 36 months of approval | Every loan gets the same time to fail. "Ever charged off" favours recent loans | `config.yaml` |
| Start in fiscal 2001 | Industry codes are missing for about half of earlier loans | `config.yaml` |
| No state, city or zip | They can stand in for protected groups | `scorecard/data.py` |
| No bank name | It appears to show the owner after later mergers | `scorecard/data.py` |
| Logistic scorecard as the main model | Easy to explain and check. Boosting gains about 0.02 AUC at best | `scorecard/woe.py` |
| 10% margin | An assumption. The report also shows 5% and 15% | `config.yaml` |

## Limits

- Only approved loans, and only those already repaid or charged off. Loans still open are missing, so bad rates are overstated, most of all for 2008.
- Charge-off comes long after default. A lender would normally use 90 days past due.
- About 2% or fewer of loans marked as paid in these years also carry a charge-off date. Counting them as bad changes AUC by less than 0.01.
- US loans with a government guarantee, 2001-2008. Not for real lending decisions.

## Data

Li, M., Mickel, A. and Taylor, S. (2018), "Should This Loan be Approved or Denied?": A Large Dataset with Class Assignment
Guidelines, *Journal of Statistics Education* 26(1), [doi:10.1080/10691898.2018.1434342](https://doi.org/10.1080/10691898.2018.1434342).
Downloaded from the teaching copy at [pengdsci/datasets](https://github.com/pengdsci/datasets) and not stored here.
