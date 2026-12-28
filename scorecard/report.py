"""Turn report/results.json into charts, report.html, a one-page summary and the README tables."""
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 12.5, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": "#e7e7e7", "axes.axisbelow": True, "svg.fonttype": "none", "svg.hashsalt": "x"})
SECTORS = {"23": "Construction", "32": "Manufacturing (wood, paper, chemicals)", "33": "Manufacturing (metal, machinery)", "42": "Wholesale", "44": "Retail (stores, food, cars)",
           "45": "Retail (general, other)", "48": "Transport", "54": "Professional services", "56": "Admin and building services", "62": "Health care",
           "71": "Arts and recreation", "72": "Hotels and restaurants", "81": "Repair and personal services", "other": "Other"}
pc = lambda v, k=1: f"{100 * v:.{k}f}%"


def charts(R):
    Y = R["years"]
    ys = [int(y) for y in Y]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    lo, hi, act, v1 = ([100 * f(r) for r in Y.values()] for f in (lambda r: r["pd36"]["baseline"], lambda r: r["pd36"]["severe"], lambda r: r["actual"], lambda r: r["v1"]["pd"]))
    mid = [100 * r["pd36"]["downturn"] for r in Y.values()]
    ax.bar(ys, [h - l for l, h in zip(lo, hi)], bottom=lo, width=.34, color="#b6d5f8", label="Predicted: baseline to severe")
    ax.hlines(mid, [y - .17 for y in ys], [y + .17 for y in ys], color=BLUE, lw=3, label="Predicted: downturn")
    ax.plot(ys, act, "o", color=ORANGE, ms=10, mec="white", mew=2, label="Actual")
    for y, v in zip(ys, act):
        ax.annotate(f"{v:.1f}%", (y + .2, v), (4, -4), textcoords="offset points")
    ax.set(ylim=(0, 28), xticks=ys, title="Actual losses against the predicted range", ylabel="% charged off in 36 months", xlabel="Year loans were approved")
    ax.margins(x=.1); ax.legend(frameon=False, loc="upper left", fontsize=10)
    fig.tight_layout(); fig.savefig("report/range.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for f, c, lab in ((lambda r: r["leaky_auc"], ORANGE, "With the overwritten term field (wrong)"), (lambda r: r["boosting"]["auc"], AQUA, "Gradient boosting"),
                      (lambda r: r["scorecard"]["auc"], BLUE, "Scorecard")):
        ax.plot(ys, [f(r) for r in Y.values()], color=c, lw=2, marker="o", ms=8, mec="white", mew=2, label=lab)
    for y, r in zip(ys, Y.values()):
        ax.annotate(f"{r['leaky_auc']:.2f}", (y, r["leaky_auc"]), (0, 9), textcoords="offset points", ha="center")
        ax.annotate(f"{r['scorecard']['auc']:.2f}", (y, r["scorecard"]["auc"]), (0, -18), textcoords="offset points", ha="center")
    ax.set(ylim=(.5, 1), xticks=ys, title="One leaky field makes a modest model look excellent", ylabel="AUC (0.5 = guessing)", xlabel="Year loans were approved")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(.5, .55), fontsize=10)
    fig.tight_layout(); fig.savefig("report/leakage.png", dpi=160); plt.close(fig)


    c = R["curve"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    e, v = c["edges"], c["effect"]
    ax.stairs(v, e, color=BLUE, lw=2, baseline=None)
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set(xscale="log", xlim=(5000, 2e6), title="What the explainable model learned about loan size", ylabel="Effect on risk (log-odds)", xlabel="Loan amount")
    ax.set_xticks([1e4, 1e5, 1e6], ["$10,000", "$100,000", "$1 million"])
    ax.annotate("riskier than average", (.99, .93), xycoords="axes fraction", ha="right", color=GREY)
    ax.annotate("safer than average", (.01, .05), xycoords="axes fraction", ha="left", color=GREY)
    fig.tight_layout(); fig.savefig("report/curve.png", dpi=160); plt.close(fig)


def tables(R):
    m = ["| Approved in | Scorecard | Boosting | Boosting with fixed directions | Explainable boosting | Home-service: scorecard | Home-service: explainable |", "|---|---|---|---|---|---|---|"]
    for y, r in R["years"].items():
        x = r["more"]
        m.append(f"| {y} | {r['scorecard']['auc']:.3f} | {r['boosting']['auc']:.3f} | {x['fixed']['auc']:.3f} | {x['explainable']['auc']:.3f} | {r['home']['auc']:.3f} | {x['explainable']['home']:.3f} |")
    a = ["| Approved in | Loans tested | Scorecard AUC (95% range) | First version | Boosting | Home-service loans | With leaky term |", "|---|---|---|---|---|---|---|"]
    b = ["| Approved in | Baseline | Downturn | Severe | Actual | First version |", "|---|---|---|---|---|---|"]
    c = ["| Approved in | Baseline | Downturn | Severe | Actual | Weighted lifetime ECL, $M | Actual loss, $M |", "|---|---|---|---|---|---|---|"]
    for y, r in R["years"].items():
        p, l = r["pd36"], r["life"]
        a.append(f"| {y} | {r['n']:,} | {r['scorecard']['auc']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f}) | {r['v1']['auc']:.3f} | {r['boosting']['auc']:.3f} | {r['home']['auc']:.3f} | {r['leaky_auc']:.3f} |")
        b.append(f"| {y} | {pc(p['baseline'])} | {pc(p['downturn'])} | {pc(p['severe'])} | {pc(r['actual'])} | {pc(r['v1']['pd'])} |")
        c.append(f"| {y} | {pc(l['baseline'])} | {pc(l['downturn'])} | {pc(l['severe'])} | {pc(r['actual_life'])} | {r['ecl_life_weighted'][0] / 1e6:,.0f} | {r['actual_life_loss'] / 1e6:,.0f} |")
    return {"MODELS": "\n".join(m), "RANKING": "\n".join(a), "LEVEL": "\n".join(b), "LIFETIME": "\n".join(c)}


def html_table(md):
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in md.split("\n") if not l.startswith("|---")]
    cell = lambda r, t: "<tr>" + "".join(f"<{t}>{c}</{t}>" for c in r) + "</tr>"
    return "<div class=w><table>" + cell(rows[0], "th") + "".join(cell(r, "td") for r in rows[1:]) + "</table></div>"


def main():
    import base64
    R = json.load(open("report/results.json"))
    Y, T = R["years"], tables(R)
    charts(R)
    s = open("README.md").read()
    for k, v in T.items():
        s = re.sub(rf"(<!--{k}-->\n).*?(\n<!--/{k}-->)", lambda m: m[1] + v + m[2], s, flags=re.S)
    open("README.md", "w").write(s)
    img = lambda f, alt: f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode(open(f"report/{f}.png", "rb").read()).decode()}">'
    r7 = Y["2007"]
    rs = list(Y.values())
    span = lambda f, k=0: f"{pc(min(map(f, rs)), k)}-{pc(max(map(f, rs)), k)}"
    auc = lambda f: f"{min(map(f, rs)):.2f}-{max(map(f, rs)):.2f}"
    gain = lambda g, n: f"${r7['profit_gain'][g][n] / 1e6:,.0f}M"
    import csv
    pts = list(csv.DictReader(open("report/scorecard_points.csv")))
    pt = "| Variable | Group | Loans | Bad rate | Points |\n|---|---|---|---|---|\n" + "\n".join(
        f"| {p['variable'].replace('_', ' ')} | {SECTORS.get(p['group'], p['group']) if p['variable'] == 'sector' else p['group']} | {int(p['loans']):,} | {pc(float(p['bad_rate']))} | {float(p['points']):.0f} |" for p in pts)
    body = f"""<h1>Small-business credit scorecard</h1>
<p class=lead>How likely is a small-business loan to be charged off within three years, and how bad could it get in a downturn? Built on US Small Business Administration loans
and tested on {sum(r['n'] for r in rs):,} loans approved later, in 2005-2008.</p>
<ul><li><b>Loss level:</b> the actual three-year loss was inside the predicted range for 2006 and 2007, and just above it for 2005 and 2008. The baseline alone was too low every year.</li>
<li><b>Ranking:</b> modest (AUC {auc(lambda r: r['scorecard']['auc'])}). Application facts alone are not enough to approve or decline automatically.</li>
<li><b>Small loans lose more per dollar:</b> the riskiest {span(lambda r: r['worst_dollars'][1])} of loans held only 20% of the money but {span(lambda r: r['worst_dollars'][0])} of the dollars lost.</li></ul>
<h2>1. How bad could it get?</h2>
<p>The baseline assumes losses stay at their latest pace. The other two scenarios follow a fixed rule based on the Federal Reserve's charge-off rate on business loans, using only figures published by the scoring date:
<b>downturn</b> means losses return to their average since 1985, and <b>severe</b> means they return to their worst four quarters since 1985. For 2007 loans that means {r7['multipliers']['downturn']:.1f} and {r7['multipliers']['severe']:.1f} times today's odds.</p>
{img('range', 'Predicted range and actual charge-off rate by year')}{html_table(T['LEVEL'])}
<h2>2. Ranking, and the field that would have fooled us</h2>
<p>Adding the loan term lifts AUC to {auc(lambda r: r['leaky_auc'])}, but that is an error. {pc(R['term_multiple12']['paid'], 0)} of repaid loans have a term in whole years, against {pc(R['term_multiple12']['charged_off'], 0)} of charged-off loans:
the field appears to have been overwritten after default. It is not used.</p>
{img('leakage', 'AUC by year for the scorecard, boosting and the leaky model')}{html_table(T['RANKING'])}
<h2>3. Do more advanced models help?</h2>
<p><b>A little.</b> An explainable boosting model (EBM) beat the scorecard every year, by {min(r['more']['explainable']['auc'] - r['scorecard']['auc'] for r in rs):.3f} to {max(r['more']['explainable']['auc'] - r['scorecard']['auc'] for r in rs):.3f} AUC,
and did as well as or better than ordinary boosting. It adds up one curve per variable plus five pairs of variables, so each score can still be broken down. Boosting with fixed directions, where a bigger loan or business may never score as riskier, cost less than 0.01 AUC compared with free boosting.</p>
{html_table(T['MODELS'])}{img('curve', 'Effect of loan amount on risk in the explainable model')}
<p>The scorecard stays as the main model for the loss range and the cut-off, because it is simplest to check. The EBM is the one to test next. No model gets above 0.68, which suggests that the data is the limit.</p>
<h2>4. Where the money is lost</h2>
<p>Risky loans tend to be small. For 2007, the riskiest loans holding 20% of the dollars were {pc(r7['worst_dollars'][1], 0)} of all loans and {pc(r7['worst_dollars'][0], 0)} of the dollars lost.
Taking the riskiest 20% of <i>loans</i> instead finds only {pc(r7['worst_loans_bads'], 0)} of the failures. So the score mostly says that small loans lose more per dollar. That helps with pricing and limits, but it does not pick out individual failures well.</p>
<h2>5. Using the PD to set a cut-off</h2>
<p>Approve while (1 - PD) x margin is above PD x loss rate. With an <b>assumed</b> 10% margin and a {pc(r7['lgd'], 0)} loss rate, the limit is a PD of {pc(r7['cut'])}. Compared with approving every 2007 loan, the baseline PD would have added {gain('0.1', 'baseline')}
and the scenario-weighted PD {gain('0.1', 'weighted')} (at a 5% margin, {gain('0.05', 'baseline')} and {gain('0.05', 'weighted')}; at 15%, {gain('0.15', 'baseline')} and {gain('0.15', 'weighted')}), while declining {pc(1 - r7['approved_weighted'], 0)} of loans.
This looks good because a crisis followed. In a normal year, the same rule would turn away many good customers.</p>
<h2>6. Lifetime loss (IFRS 9 style): still too low</h2>
<p>Lifetime means 84 months. A scenario lasts three years, then losses return to the baseline pace. Weights of 60%, 30% and 10% are assumptions. <b>Even the severe scenario falls short of what happened</b>, because losses stayed high for longer than three years. These numbers should not be used to set an allowance.</p>{html_table(T['LIFETIME'])}
<h2>7. What changed from the first version</h2>
<ul><li><b>Uses the newest loans.</b> Each completed year of a loan's life is now one training row, so a loan approved 14 months ago already counts. The first version waited 36 months.</li>
<li><b>Adds downturn scenarios.</b> The first version gave one number, based on calm years.</li>
<li><b>How it was tested.</b> The design was chosen on 2004-2005 loans, then run on 2006-2008. State, detailed industry and extra ratios were tried and dropped because they did not help. The first version's results for all years had already been seen, so this is not a fully blind test.</li></ul>
<h2>8. Limits</h2><ul>
<li>Only approved loans are here, so the model says nothing direct about declined applicants.</li>
<li>The file holds only loans that were repaid or charged off. Loans still open are missing, which overstates actual loss rates, most of all for 2008.</li>
<li>Charge-off is a late and narrow definition of default. A lender would normally use 90 days past due.</li>
<li>There are no payment histories, bank balances or bureau scores. Those would probably add more than a more complex model.</li>
<li>State, city and zip are left out because they can stand in for protected groups. No fairness test was possible.</li>
<li>The Federal Reserve series was read in 2026 and may include later revisions.</li>
<li>US loans with a government guarantee, 2001-2008. Not for real lending decisions.</li></ul>
<h2>Appendix: points in the latest scorecard</h2><p>Higher points mean lower risk. Every 20 points doubles the odds of getting through a year without a charge-off. "Loans" counts loan-years.</p>{html_table(pt)}"""
    css = """body{font:16px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:820px;margin:36px auto;padding:0 18px}h1{font-size:30px;margin-bottom:6px}h2{font-size:20px;margin-top:34px}.lead{font-size:18px}
img{width:100%;margin:8px 0}.w{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}th,td{text-align:left;padding:6px 9px;border-bottom:1px solid #e7e7e7;vertical-align:top}th{color:#666}"""
    open("report/report.html", "w").write(f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Small-business credit scorecard</title><style>{css}</style>{body}</html>')
    summary(R)


def summary(R):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle as S
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer
    r = R["years"]["2007"]
    b = S("b", fontName="Helvetica", fontSize=11, leading=15, spaceAfter=6, textColor=colors.HexColor(INK))
    h = S("h", parent=b, fontName="Helvetica-Bold", fontSize=12.5, spaceBefore=6, spaceAfter=3)
    t = S("t", parent=h, fontSize=19, leading=24)
    rs = R["years"].values()
    x = [Paragraph("How risky are these small-business loans?", t),
         Paragraph("<b>Use the model to plan for losses and set prices or limits, not to approve or decline automatically.</b> It gives a useful range for a downturn, but it cannot reliably pick out each loan that will fail.", b),
         Paragraph("What we tested", h),
         Paragraph(f"The model learned from older US Small Business Administration loans and was tested on {sum(v['n'] for v in rs):,} loans approved later, in 2005-2008. It used only what was known at the time.", b),
         Paragraph("What we found", h),
         Paragraph(f"<b>A range was far more useful than one number.</b> For 2007 loans, losses at their current pace meant {pc(r['pd36']['baseline'], 0)} would fail. The downturn scenarios gave {pc(r['pd36']['downturn'], 0)} to {pc(r['pd36']['severe'], 0)}. In fact, {pc(r['actual'], 0)} failed.", b),
         Image("report/range.png", 370, 195),
         Paragraph(f"<b>Small loans lose more per dollar.</b> The riskiest {pc(r['worst_dollars'][1], 0)} of 2007 loans held 20% of the money but {pc(r['worst_dollars'][0], 0)} of the dollars lost.", b),
         Paragraph("<b>One data field would have fooled us.</b> The loan term appears to have been changed after loans failed. Using it makes the model look excellent, so we left it out.", b),
         Paragraph("What we recommend", h),
         Paragraph("1. Plan for the range, not only the baseline. Losses over seven years were worse than even the severe case.", b),
         Paragraph("2. Add live business data, such as payment volumes, before trying a more complex model.", b),
         Paragraph("3. Compare actual with expected losses every month and update the model.", b), Spacer(1, 2),
         Paragraph("Failure means charged off within 36 months of approval. The data leaves out loans still open, so actual failure rates are somewhat overstated.", S("n", parent=b, fontSize=9, leading=12, textColor=colors.HexColor(GREY)))]
    SimpleDocTemplate("report/summary.pdf", pagesize=letter, leftMargin=60, rightMargin=60, topMargin=44, bottomMargin=40,
                      title="Small-business credit scorecard: summary", invariant=1).build(x)


if __name__ == "__main__":
    main()
