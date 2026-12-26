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


def charts(Y):
    ys = list(Y)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for key, c, lab in ((lambda r: r["leaky_auc"], ORANGE, "With the overwritten term field (wrong)"),
                        (lambda r: r["boosting"]["auc"], AQUA, "Gradient boosting"), (lambda r: r["scorecard"]["auc"], BLUE, "Scorecard")):
        v = [key(Y[y]) for y in ys]
        ax.plot(ys, v, color=c, lw=2, marker="o", ms=8, mec="white", mew=2, label=lab)
    for y in ys:
        ax.annotate(f"{Y[y]['leaky_auc']:.2f}", (y, Y[y]["leaky_auc"]), (0, 9), textcoords="offset points", ha="center")
        lo = min(Y[y]["scorecard"]["auc"], Y[y]["boosting"]["auc"])
        ax.annotate(f"{Y[y]['scorecard']['auc']:.2f}", (y, lo), (0, -18), textcoords="offset points", ha="center")
    ax.set(ylim=(.5, 1), title="One leaky field makes a modest model look excellent", ylabel="AUC (0.5 = guessing)", xlabel="Year loans were approved")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(.5, .52), fontsize=10)
    fig.tight_layout(); fig.savefig("report/leakage.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for k, c, lab in (("actual", ORANGE, "Actual"), ("recalibrated", AQUA, "Recalibrated"), ("predicted", BLUE, "Predicted")):
        v = [100 * Y[y][k] for y in ys]
        ax.plot(ys, v, color=c, lw=2, marker="o", ms=8, mec="white", mew=2, label=lab)
        ax.annotate(f"{v[-1]:.1f}%", (ys[-1], v[-1]), (10, 5 if k == "recalibrated" else -7 if k == "predicted" else -4), textcoords="offset points")
    ax.set(ylim=(0, 24), title="Losses rose far faster than the model expected", ylabel="% charged off in 36 months", xlabel="Year loans were approved")
    ax.margins(x=.12); ax.legend(frameon=False, loc="upper left", fontsize=10)
    fig.tight_layout(); fig.savefig("report/calibration.png", dpi=160); plt.close(fig)

    r = Y["2007"]["riskiest20"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    v = [20, 100 * r["bads"], 100 * r["loss"]]
    ax.barh(["Share of loans", "Share of charge-offs", "Share of dollars lost"], v, color=BLUE, height=.5)
    for i, x in enumerate(v):
        ax.annotate(f"{x:.0f}%", (x, i), (6, -4), textcoords="offset points")
    ax.invert_yaxis(); ax.grid(False); ax.set(xlim=(0, 32), title="The riskiest fifth of 2007 loans were mostly small", xticks=[])
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout(); fig.savefig("report/dollars.png", dpi=160); plt.close(fig)


def tables(R):
    Y = R["years"]
    a = ["| Approved in | Trained on | Loans tested | Scorecard AUC (95% range) | KS | Boosting AUC | Home-service AUC | AUC with leaky term |", "|---|---|---|---|---|---|---|---|"]
    b = ["| Approved in | Predicted | Recalibrated | Actual | Actual / predicted | Score drift (PSI) |", "|---|---|---|---|---|---|"]
    c = ["| Approved in | Predicted lifetime charge-offs (84 months) | Actual | 12-month ECL, $M | Lifetime ECL, $M | Lifetime ECL after SBA guarantee, $M |", "|---|---|---|---|---|---|"]
    for y, r in Y.items():
        s, e = r["scorecard"], r["ecl"]
        t = f"{r['train'][0]}" if r["train"][0] == r["train"][1] else f"{r['train'][0]}-{r['train'][1]}"
        a.append(f"| {y} | {t} | {r['n']:,} | {s['auc']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f}) | {s['ks']:.2f} | {r['boosting']['auc']:.3f} | {r['home']['auc']:.3f} | {r['leaky_auc']:.3f} |")
        b.append(f"| {y} | {pc(r['predicted'])} | {pc(r['recalibrated'])} | {pc(r['actual'])} | {r['actual'] / r['predicted']:.1f}x | {r['psi']:.2f} |")
        c.append(f"| {y} | {pc(e['pd_life'])} | {pc(e['actual84'])} | {e['ecl12'] / 1e6:,.0f} | {e['ecl_life'] / 1e6:,.0f} | {e['ecl_life_own'] / 1e6:,.0f} |")
    return {"RANKING": "\n".join(a), "CALIBRATION": "\n".join(b), "ECL": "\n".join(c)}


def html_table(md):
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in md.split("\n") if not l.startswith("|---")]
    cell = lambda r, t: "<tr>" + "".join(f"<{t}>{c}</{t}>" for c in r) + "</tr>"
    return "<div class=w><table>" + cell(rows[0], "th") + "".join(cell(r, "td") for r in rows[1:]) + "</table></div>"


def main():
    import base64
    R = json.load(open("report/results.json"))
    Y, T = R["years"], tables(R)
    charts(Y)
    s = open("README.md").read()
    for k, v in T.items():
        s = re.sub(rf"(<!--{k}-->\n).*?(\n<!--/{k}-->)", lambda m: m[1] + v + m[2], s, flags=re.S)
    open("README.md", "w").write(s)
    img = lambda f, alt: f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode(open(f"report/{f}.png", "rb").read()).decode()}">'
    r7, m7 = Y["2007"], Y["2007"]["margin_test"]
    aucs = [r["scorecard"]["auc"] for r in Y.values()]
    leaks = [r["leaky_auc"] for r in Y.values()]
    gain = lambda g, n: f"${m7[g][n] / 1e6:,.0f}M"
    import csv
    pts = list(csv.DictReader(open("report/scorecard_points.csv")))
    pt = "| Variable | Group | Loans | Bad rate | Points |\n|---|---|---|---|---|\n" + "\n".join(
        f"| {p['variable'].replace('_', ' ')} | {SECTORS.get(p['group'], p['group']) if p['variable'] == 'sector' else p['group']} | {int(p['loans']):,} | {pc(float(p['bad_rate']))} | {float(p['points']):.0f} |" for p in pts)
    body = f"""<h1>Small-business credit scorecard</h1>
<p class=lead>Can facts known on the approval date tell us which small-business loans will be charged off within three years? Tested on
{sum(r['n'] for r in Y.values()):,} later US Small Business Administration loans: <b>a little, and not well enough to use alone.</b></p>
<h2>1. Ranking is modest, and one field can hide that</h2>
<p>The scorecard's AUC is {min(aucs):.2f} to {max(aucs):.2f} on later years. Adding the loan term lifts it to {min(leaks):.2f}-{max(leaks):.2f}, but that is an error.
{pc(R['term_multiple12']['paid'], 0)} of repaid loans have a term in whole years, against {pc(R['term_multiple12']['charged_off'], 0)} of charged-off loans: the field was overwritten after default.
With a random split and an "ever charged off" label as well, AUC reaches {R['shortcut_auc']:.2f}.</p>
{img('leakage', 'AUC by year: scorecard and boosting near 0.6, leaky model near 0.9')}{html_table(T['RANKING'])}
<p>Gradient boosting beats the scorecard in three of four years, by 0.01 to 0.02. That small gain does not clearly justify a harder-to-explain model.</p>
<h2>2. The predicted level failed in the crisis</h2>
<p>For 2007 loans the model expected {pc(r7['predicted'])} to be charged off. The actual figure was {pc(r7['actual'])}. Recalibrating to the latest 12 months of charge-offs, using only information available then,
moved the estimate to {pc(r7['recalibrated'])}. It pointed the right way but was still far too low: past losses cannot show a downturn that has not happened yet. A forward-looking economic scenario is needed.</p>
{img('calibration', 'Predicted, recalibrated and actual charge-off rates by year')}{html_table(T['CALIBRATION'])}
<h2>3. Counting bad loans is not the same as counting dollars</h2>
<p>Declining the riskiest fifth of 2007 loans would have avoided {pc(r7['riskiest20']['bads'], 0)} of charge-offs but only {pc(r7['riskiest20']['loss'], 0)} of dollars lost, because small loans score as riskier.</p>
{img('dollars', 'Riskiest fifth: 20% of loans, 25% of charge-offs, 6% of dollars lost')}
<h2>4. The approval cut-off depends on the PD level</h2>
<p>Approve while (1 - PD) x margin is above PD x loss rate. With an <b>assumed</b> 10% margin and the loss rate seen in training ({pc(r7['lgd_train'], 0)} of the amount approved), the limit is a PD of {pc(r7['cut'])}.
For 2007 loans, compared with approving everyone, original PDs changed profit by {gain('0.1', 'original PD')} and recalibrated PDs by {gain('0.1', 'recalibrated PD')}. With a 5% margin the gains are {gain('0.05', 'original PD')} and {gain('0.05', 'recalibrated PD')}; with 15%, {gain('0.15', 'original PD')} and {gain('0.15', 'recalibrated PD')}.
These figures count charge-offs in the first 36 months only.</p>
<h2>5. Link to IFRS 9</h2>
<p>ECL = PD x LGD x exposure, shown before discounting and using recalibrated PDs. Charge-off is recorded long after default, so 12-month PD is read from 24-month charge-offs (an assumed 12-month delay). Lifetime PD extends the 36-month PD to 84 months using how older cohorts developed.
Lifetime loss is still understated because the crisis was not in the history.</p>{html_table(T['ECL'])}
<h2>6. Limits</h2><ul>
<li>Only approved loans are here, so the model says nothing direct about declined applicants.</li>
<li>The file holds only loans that were repaid or charged off. Loans still open are missing, which overstates bad rates, most of all for 2008.</li>
<li>Charge-off is a late and narrow definition of default. A lender would normally use 90 days past due.</li>
<li>There are no payment histories, bank balances or bureau scores. Those would probably add more than a more complex model.</li>
<li>State, city and zip are left out because they can stand in for protected groups. No fairness test was possible.</li>
<li>These are US loans from 2001-2008 with a government guarantee. The points should not be used for real decisions.</li></ul>
<h2>Appendix: the scorecard trained on {Y['2008']['train'][0]}-{Y['2008']['train'][1]}</h2><p>Higher points mean lower risk. Every 20 points doubles the odds of being good.</p>{html_table(pt)}"""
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
    x = [Paragraph("Should we use this model to approve small-business loans?", t),
         Paragraph("<b>Not on its own.</b> It can help choose which small loans to review, but it ranks risk only modestly and missed the size of the 2008 downturn.", b),
         Paragraph("What we tested", h),
         Paragraph(f"We trained on older US Small Business Administration loans and tested on {sum(v['n'] for v in R['years'].values()):,} loans approved later, in 2005-2008. The model used only facts known on the approval date.", b),
         Paragraph("What we found", h),
         Paragraph(f"<b>It finds some risk, but not where most money is lost.</b> The riskiest fifth of 2007 loans held {pc(r['riskiest20']['bads'], 0)} of failures but only {pc(r['riskiest20']['loss'], 0)} of dollars lost.", b),
         Paragraph(f"<b>It was far too optimistic before the crisis.</b> It expected {pc(r['predicted'], 0)} of 2007 loans to fail within three years. In fact, {pc(r['actual'], 0)} did.", b),
         Image("report/calibration.png", 380, 190),
         Paragraph("<b>One data field would have fooled us.</b> The loan term was changed after loans failed. Using it makes the model look excellent, but that information does not exist on the approval date.", b),
         Paragraph("What we recommend", h),
         Paragraph("1. Use the score to send loans for review, not to approve or decline automatically.", b),
         Paragraph("2. Add live business data, such as payment volumes, before trying a more complex model.", b),
         Paragraph("3. Compare actual with expected losses every month, and add an economic downturn scenario.", b),
         Paragraph("4. Judge the model by dollars lost, not only by the number of failed loans.", b), Spacer(1, 2),
         Paragraph("Failure means charged off within 36 months of approval. The data leaves out loans still open, so failure rates are somewhat overstated.", S("n", parent=b, fontSize=9, leading=12, textColor=colors.HexColor(GREY)))]
    SimpleDocTemplate("report/summary.pdf", pagesize=letter, leftMargin=60, rightMargin=60, topMargin=44, bottomMargin=40,
                      title="Small-business credit scorecard: summary", invariant=1).build(x)


if __name__ == "__main__":
    main()
