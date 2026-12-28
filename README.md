# Small-business credit scorecard

Estimates how likely a small-business loan is to be charged off within 36 months, and how much worse that could get in a
downturn. Built on about 900,000 real US Small Business Administration (SBA) loans and tested on later years, including the 2008 crisis.

[One-page summary](report/summary.pdf) | [Full report](report/report.html) (download and open) | [Scorecard points](report/scorecard_points.csv)

![Predicted range and actual losses](report/range.png)

## What it shows

1. **A range beats one number.** One scenario rule, applied the same way every year, put the actual three-year loss inside the predicted range for 2006 and 2007.
   For 2005 and 2008 the actual was just above the range. The baseline alone was too low every year.
2. **Small loans lose more per dollar.** The riskiest 69-74% of loans held only 20% of the money but 50-62% of the dollars lost.
3. **Check when a field was written.** `Term` looks like the contract length but appears to have been overwritten when a loan failed. Letting it in lifts AUC from
   about 0.6 to 0.9, so it is banned.

**What it does not do:** ranking single loans is modest (AUC 0.61-0.66 for the scorecard, 0.63-0.68 for the best model), and lifetime losses in the crisis were worse than even the severe scenario.
It suits loss planning, pricing and limits, not automatic decisions.

## Results

Every number uses only what was known when each test year began. Years are US fiscal years (October to September).

**Ranking (AUC)**

<!--RANKING-->
| Approved in | Loans tested | Scorecard AUC (95% range) | First version | Boosting | Home-service loans | With leaky term |
|---|---|---|---|---|---|---|
| 2005 | 76,958 | 0.657 (0.650-0.665) | 0.635 | 0.666 | 0.617 | 0.910 |
| 2006 | 75,756 | 0.626 (0.621-0.632) | 0.597 | 0.639 | 0.584 | 0.909 |
| 2007 | 71,649 | 0.606 (0.602-0.610) | 0.603 | 0.625 | 0.563 | 0.896 |
| 2008 | 39,458 | 0.643 (0.638-0.648) | 0.639 | 0.667 | 0.600 | 0.918 |
<!--/RANKING-->

**Do more advanced models help? (AUC)**

<!--MODELS-->
| Approved in | Scorecard | Boosting | Boosting with fixed directions | Explainable boosting | Home-service: scorecard | Home-service: explainable |
|---|---|---|---|---|---|---|
| 2005 | 0.657 | 0.666 | 0.662 | 0.676 | 0.617 | 0.645 |
| 2006 | 0.626 | 0.639 | 0.632 | 0.642 | 0.584 | 0.599 |
| 2007 | 0.606 | 0.625 | 0.619 | 0.629 | 0.563 | 0.589 |
| 2008 | 0.643 | 0.667 | 0.661 | 0.667 | 0.600 | 0.635 |
<!--/MODELS-->

An explainable boosting model (EBM) beats the scorecard by about 0.02 every year and can still be broken down variable by variable. "Fixed directions" means a bigger
loan or business may never score as riskier. No model gets above 0.68, which suggests the data is the limit. The scorecard still drives the results below.

**Charged off within 36 months**

<!--LEVEL-->
| Approved in | Baseline | Downturn | Severe | Actual | First version |
|---|---|---|---|---|---|
| 2005 | 2.5% | 2.8% | 5.3% | 5.4% | 2.2% |
| 2006 | 2.3% | 6.1% | 11.6% | 9.9% | 2.2% |
| 2007 | 4.3% | 13.8% | 24.8% | 17.2% | 3.1% |
| 2008 | 4.7% | 10.8% | 20.6% | 21.1% | 3.5% |
<!--/LEVEL-->

**Charged off within 84 months**

<!--LIFETIME-->
| Approved in | Baseline | Downturn | Severe | Actual | Weighted lifetime ECL, $M | Actual loss, $M |
|---|---|---|---|---|---|---|
| 2005 | 11.4% | 11.6% | 13.9% | 22.7% | 453 | 998 |
| 2006 | 7.9% | 11.4% | 16.5% | 32.7% | 241 | 1,510 |
| 2007 | 15.1% | 23.0% | 32.4% | 41.8% | 446 | 1,874 |
| 2008 | 15.6% | 20.7% | 28.9% | 41.2% | 269 | 1,149 |
<!--/LIFETIME-->

## How it works

1. **Loan-years.** Each completed year of a loan's life is one training row, so loans approved recently already teach the model about early losses.
2. **Scorecard.** Variables are grouped, turned into weight of evidence, and fitted with a logistic regression. Three kinds of boosting are the challengers.
3. **Current level.** Yearly PDs are scaled by actual / expected charge-offs in the latest 12 months.
4. **Scenarios.** Federal Reserve data on business-loan charge-offs sets the multipliers: *downturn* is a return to the average since 1985, *severe* a return to the
   worst four quarters since 1985.
5. **Expected loss.** PD x loss rate x amount, for 12 months and lifetime, before discounting.

"First version" in the tables waited for a full 36-month outcome and had no scenarios. The new design was chosen on 2004-2005 loans and then run on 2006-2008, but the first
version's results for those years had already been seen, so this is not a fully blind test.

## Run it

```bash
pip install -r requirements.txt
python tools/get_data.py       # about 210 MB
python -m scorecard.run        # about 5-10 minutes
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
| Logistic scorecard as the main model | Easiest to check. The best alternative, an EBM, gains about 0.02 AUC | `scorecard/woe.py` |
| Scenario weights 60/30/10 | An assumption, used only for expected loss and the cut-off | `config.yaml` |
| 10% margin | An assumption. The report also shows 5% and 15% | `config.yaml` |

## Limits

- Only approved loans, and only those already repaid or charged off. Loans still open are missing, so bad rates are overstated, most of all for 2008.
- Charge-off comes long after default. A lender would normally use 90 days past due.
- A few loans marked as paid also carry a charge-off date. They are counted as paid.
- The Federal Reserve series was read in 2026 and may include later revisions.
- US loans with a government guarantee, 2001-2008. Not for real lending decisions.

## Data

Li, M., Mickel, A. and Taylor, S. (2018), "Should This Loan be Approved or Denied?": A Large Dataset with Class Assignment
Guidelines, *Journal of Statistics Education* 26(1), [doi:10.1080/10691898.2018.1434342](https://doi.org/10.1080/10691898.2018.1434342).
Downloaded from the teaching copy at [pengdsci/datasets](https://github.com/pengdsci/datasets) and not stored here.

Charge-off rate on business loans, all commercial banks: Board of Governors of the Federal Reserve System, series
[CORBLACBS](https://fred.stlouisfed.org/data/CORBLACBS), stored in `inputs/`.
