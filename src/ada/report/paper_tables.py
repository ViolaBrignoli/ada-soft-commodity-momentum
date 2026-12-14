"""
paper_tables.py
===============

Stage 6: turns the result tables (results/tables/*.csv) into the ready-to-typeset LaTeX tables of the
paper, in paper/tables/*.tex. Course requirement 4.11: every table of the paper is produced by code.
The numbers are copied from the CSV files by this script, never typed by hand.

Every table is a booktabs `tabular` that fits the text column: natural width, centred, scaled down only if too wide.
The files contain only the table body; the caption and the table environment are in paper/main.tex.

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in AI_USE.md and in the appendix of the paper).

Run:   PYTHONPATH=src python -m ada.report.paper_tables                 # writes paper/tables/
       PYTHONPATH=src python -m ada.report.paper_tables --out some/dir  # another output folder
Needs: the output of report.py and of the studies; a table whose input is missing is skipped with a message.
LaTeX packages used by the tables: booktabs, tabularx, colortbl (row shading), array.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ada import config as cfg

OUT_DEFAULT = cfg.WORK / "paper" / "tables" if cfg.VARIANT == "main" else cfg.RESULTS_DIR / "latex"

MODEL_NAMES = {"ridge": "Ridge", "lasso": "Lasso", "logit": "Logit", "hgb": "Boosting",
               "gp": "Gaussian process", "lstm": "LSTM"}
MODEL_ORDER = ["ridge", "lasso", "logit", "hgb", "gp", "lstm"]
FSETS = list(cfg.CORE_SETS)             # columns of the H1 tables; the weather-in-time sets have their own table (tab_time)
SHADE = "\\rowcolor{rowgray}"


# ---------------------------------------------------------------------------
# Facts that depend on the data (never typed by hand: they change with the sample version)
# ---------------------------------------------------------------------------

def headline_strategy() -> str:
    """The headline strategy key chosen on the development years, e.g. 'gp|PCWF|filter' (written by report.py)."""
    import json
    return json.loads((cfg.TABLE_DIR / "headline.json").read_text())["headline_strategy"]


def chosen_cell() -> tuple[str, str]:
    """(crowding level, weather class) of the cell chosen on the development years (read from interaction_test.csv)."""
    t = pd.read_csv(cfg.TABLE_DIR / "interaction_test.csv")
    m = re.search(r"'(\w+) crowding, (\w+) weather'", t["statistic"].iloc[0])
    return m.group(1), m.group(2)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x))


_COMMODITY_WORDS = {"cocoa", "coffee", "sugar", "corn", "wheat", "soybeans", "orange_juice"}


def region_label(key: str) -> str:
    """'ivory_coast_cocoa' -> 'Ivory Coast (cocoa)'; the commodity is the last word (or the last two: orange juice)."""
    parts = key.split("_")
    place = key.replace("_", " ").capitalize()
    commodity = ""
    for k in (2, 1):
        if "_".join(parts[-k:]) in _COMMODITY_WORDS:
            place = " ".join(w.capitalize() for w in parts[:-k])
            commodity = f" ({' '.join(parts[-k:])})"
            break
    place = place.replace("Sao Paulo", "S\\~ao Paulo").replace("Centre South", "Centre-South")
    return place + commodity


def num(x, nd: int = 3, sign: bool = False) -> str:
    """A number with a typographic minus. With sign=True positive numbers get an invisible minus,
    so that the digits of a column of mixed signs line up."""
    if _missing(x):
        return "--"
    s = f"{x:.{nd}f}"
    if s.startswith("-"):
        if float(s) == 0:          # "-0.000" is just zero
            return ("\\phantom{$-$}" if sign else "") + s[1:]
        return "$-$" + s[1:]
    return ("\\phantom{$-$}" + s) if sign else s


def ci(lo, hi, nd: int = 3) -> str:
    if _missing(lo) or _missing(hi):
        return "--"
    return f"[{num(lo, nd)}, {num(hi, nd)}]"


def pct(x, nd: int = 1) -> str:
    return num(100 * x, nd)


def pval(p, nd: int = 3) -> str:
    if _missing(p):
        return "--"
    return f"$<${10 ** -nd:.{nd}f}" if p < 10 ** -nd else f"{p:.{nd}f}"


def bold(s: str) -> str:
    return f"\\textbf{{{s}}}"


# Tables of the simulations on fake data do not depend on the universe or the weather source, so the variants
# (softs3, nasa) read the ones of the primary run.
UNIVERSE_INDEPENDENT = {"power_analysis", "power_analysis_worlds", "sample_size", "sample_size_rows_needed",
                        "sample_size_worlds"}


def read(name: str) -> pd.DataFrame:
    path = cfg.TABLE_DIR / f"{name}.csv"
    if not path.exists() and name in UNIVERSE_INDEPENDENT:
        path = cfg.results_dir("main") / "tables" / f"{name}.csv"
    return pd.read_csv(path)


def tab(align: str, lines: list[str]) -> str:
    """A booktabs table that always fits the text column: it is set at its natural width and centred, and
    scaled down only if it is wider than the column."""
    return ("\\begingroup\\sbox2{\\begin{tabular}{" + align + "}\n"
            + "\n".join(lines) + "\n\\end{tabular}}%\n"
            "\\ifdim\\wd2>\\linewidth\\resizebox{\\linewidth}{!}{\\usebox2}\\else"
            "\\hbox to\\linewidth{\\hss\\usebox2\\hss}\\fi\\endgroup\n")


def note(text: str) -> str:
    return f"\\par\\smallskip\n{{\\scriptsize {text}}}\n"


def write(out: Path, name: str, content: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.tex").write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def table_dataset() -> str:
    d = read("dataset_description")
    lines = ["\\toprule",
             "Commodity & First week & Weeks & Labelled trades & Long trades (\\%) & Profitable trades (\\%) \\\\",
             "\\midrule"]
    for _, r in d.iterrows():
        lines.append(f"{r['asset'].replace('_', ' ').capitalize()} & {r['first_week']} & {int(r['rows']):,} & {int(r['labelled_rows']):,} & "
                     f"{num(r['share_long_trades_%'], 1)} & {num(r['share_profitable_%'], 1)} \\\\".replace(",", "{,}"))
    tot_rows, tot_lab = int(d["rows"].sum()), int(d["labelled_rows"].sum())
    w_long = np.average(d["share_long_trades_%"], weights=d["labelled_rows"])
    w_prof = np.average(d["share_profitable_%"], weights=d["labelled_rows"])
    lines += ["\\midrule",
              f"{bold('All')} & {d['first_week'].min()} & {tot_rows:,} & {tot_lab:,} & {num(w_long, 1)} & {num(w_prof, 1)} \\\\".replace(",", "{,}"),
              "\\bottomrule"]
    return tab("lcccrr".replace("r", "c"), lines) + note(
        "A trade is the weekly momentum position in one commodity; it is \\emph{labelled} when its four-week outcome is known. "
        f"The last week is {d['last_week'].max()}. All feature sets share exactly these rows. "
        "Shares for ``All'' are weighted by labelled trades.")


def table_auc() -> str:
    q = read("forecast_quality_test")
    t = read("auc_difference_tests_test")
    t = t[t["comparison"] == "PCWF minus P"].set_index("model")
    lines = ["\\toprule",
             " & \\multicolumn{5}{c}{AUC by feature set} & \\multicolumn{3}{c}{H1: PCWF minus P} \\\\",
             "\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}",
             "Model & P & PC & PW & PF & PCWF & $\\Delta$AUC & 95\\% interval & $p$ \\\\",
             "\\midrule"]
    present = [m for m in MODEL_ORDER if m in set(q["model"]) and m in t.index]
    for m in present:
        row = q[q["model"] == m].set_index("fset")["auc"]
        best = row.round(3).max()
        cells = [bold(num(row[f])) if round(row[f], 3) == best else num(row[f]) for f in FSETS]
        r = t.loc[m]
        lines.append(f"{MODEL_NAMES[m]} & " + " & ".join(cells) +
                     f" & {num(r['auc_diff'], 3, True)} & {ci(r['ci_low'], r['ci_high'])} & {pval(r['p_value'])} \\\\")
    lines.append("\\bottomrule")
    return tab("lccccccc" + "c", lines) + note(
        f"Out-of-sample AUC on the {cfg.TEST_YEARS[0]}--{cfg.TEST_YEARS[-1]} test years ({int(q['n'].max()):,} labelled trades; 0.5 = no skill). ".replace(",", "{,}") +
        "Bold: highest AUC of the row. P = prices, PC = + positioning, PW = + weather and climate, PF = + currencies, PCWF = all of them. "
        f"Intervals: 95\\% circular block bootstrap ({cfg.BOOTSTRAP_BLOCK}-week blocks, {cfg.AUC_BOOTSTRAP_DRAWS:,} draws); $p$ two-sided.".replace(",", "{,}"))


def table_time(daily: bool = False) -> str:
    """H3 (weekly) or D3 (daily): does weather that knows the calendar and has a memory (group T) add to the weather anomalies alone?"""
    pre = "daily_" if daily else ""
    q = read(pre + "forecast_quality_test")
    t = read(pre + "auc_difference_tests_test")
    sets = ["PW", "PWT", "PCWF", "PCWFT"]
    h3 = t[t["comparison"] == f"{cfg.TIME_SET} minus {cfg.TIME_BASE_SET}"].set_index("model")
    full = t[t["comparison"] == "PCWFT minus PCWF"].set_index("model")
    lines = ["\\toprule",
             " & \\multicolumn{4}{c}{AUC by feature set} & \\multicolumn{3}{c}{" + ("D3" if daily else "H3") + ": PWT minus PW} & PCWFT minus PCWF \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-9}",
             "Model & PW & PWT & PCWF & PCWFT & $\\Delta$AUC & 95\\% interval & $p$ & $\\Delta$AUC \\\\", "\\midrule"]
    for m in [m for m in MODEL_ORDER if m in set(q["model"]) and m in h3.index]:
        row = q[q["model"] == m].set_index("fset")["auc"]
        best = row[sets].round(3).max()
        cells = [bold(num(row[f])) if round(row[f], 3) == best else num(row[f]) for f in sets]
        r, f = h3.loc[m], full.loc[m]
        lines.append(f"{MODEL_NAMES[m]} & " + " & ".join(cells) +
                     f" & {num(r['auc_diff'], 3, True)} & {ci(r['ci_low'], r['ci_high'])} & {pval(r['p_value'])} & {num(f['auc_diff'], 3, True)} \\\\")
    lines.append("\\bottomrule")
    return tab("lccccccc" + "c", lines) + note(
        f"Out-of-sample AUC on the {cfg.TEST_YEARS[0]}--{cfg.TEST_YEARS[-1]} test years; bold: highest AUC of the row among these four sets. "
        "PWT adds to PW the weather in time: the 13-week anomalies weighted by the share of the window in the critical months of each growing region "
        "(crop calendar) and the rain and water-balance anomalies over 26 and 52 weeks (memory). PCWFT adds the same to PCWF. " +
        (f"One row per trading day, label = the next {cfg.DAILY_LABEL_DAYS} trading days. Intervals: 95\\% circular block bootstrap "
         f"({cfg.DAILY_BOOTSTRAP_BLOCK}-day blocks, {cfg.AUC_BOOTSTRAP_DRAWS:,} draws); $p$ two-sided.".replace(",", "{,}") if daily else
         f"Intervals: 95\\% circular block bootstrap ({cfg.BOOTSTRAP_BLOCK}-week blocks, {cfg.AUC_BOOTSTRAP_DRAWS:,} draws); $p$ two-sided.".replace(",", "{,}")))


def table_time_daily() -> str:
    return table_time(daily=True)


def table_calendar() -> str:
    """The critical months of each growing region (config.CROP_CALENDAR), as used by the weather-in-time features."""
    month = "JFMAMJJASOND"
    def bar(months):
        return "".join(f"\\textbf{{{month[i - 1]}}}" if i in months else f"\\textcolor{{gray}}{{{month[i - 1]}}}" for i in range(1, 13))
    lines = ["\\toprule", "Region (commodity) & Growth months & Frost months \\\\", "\\midrule"]
    for region, c in cfg.CROP_CALENDAR.items():
        if region in cfg.FEATURE_REGIONS:
            name = region_label(region)
            lines.append(f"{name} & {bar(c['growth'])} & {bar(c['frost']) if c['frost'] else '--'} \\\\")
    lines.append("\\bottomrule")
    return tab("lll", lines) + note(
        "Months in which weather decides the crop (growth: rain, temperature, heat, water balance) or can destroy it (frost), from public crop calendars "
        "(sources: Appendix~\\ref{app:calendar}). Bold letters are critical months.")


def table_frost() -> str:
    """Does the frost threshold ever trigger? (report.frost_by_region_table); a zero row is a constant frost feature."""
    t = read("frost_by_region")
    lines = ["\\toprule", "Region & Frost days & Weeks with frost & Coldest night ($^\\circ$C) & July 2021 ($^\\circ$C) \\\\", "\\midrule"]
    for _, r in t.iterrows():
        lines.append(f"{region_label(r['region'])} & {int(r['frost_days'])} & {int(r['weeks_with_frost'])} & "
                     f"{num(r['coldest_night_C'], 1, True)} & {num(r['coldest_night_jul2021_C'], 1, True)} \\\\")
    lines.append("\\bottomrule")
    return tab("lcccc", lines) + note(
        f"A frost day is a day with a minimum air temperature of {cfg.FROST_C:g}$^\\circ$C or below, from the ERA5 reanalysis (25 km grid), "
        f"over {int(t['weeks'].iloc[0])} weeks per region. Where the count is zero the frost feature is constant: the grid does not resolve "
        "the cold air that pools in valleys, so the frost of July 2021 in the Brazilian coffee belt is not seen at the threshold (last column: "
        "the coldest night of that month).")


def table_performance() -> str:
    te, dv = read("performance_test").set_index("Unnamed: 0"), read("performance_dev").set_index("Unnamed: 0")
    head = headline_strategy()
    hm = head.split("|")[0]
    rows = [("buy_hold", "Buy and hold"), ("momentum", "Plain momentum"), ("crowding_rule", "Momentum + crowding rule"),
            (head, f"Headline ({MODEL_NAMES[hm]}, all features)"),
            (f"{hm}|P|filter", f"{MODEL_NAMES[hm]}, prices only")]
    lines = ["\\toprule",
             " & \\multicolumn{2}{c}{Net Sharpe ratio} & \\multicolumn{4}{c}{2019--2026, at 10\\% volatility$^{a}$} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}",
             "Strategy & 2012--18 & 2019--26 & Return (\\%) & Max.\\ DD (\\%) & Turnover & Exposure$^{b}$ \\\\",
             "\\midrule"]
    for key, name in rows:
        a, b = te.loc[key], dv.loc[key]
        line = (f"{name} & {num(b['sharpe_net'], 2, True)} & {num(a['sharpe_net'], 2, True)} & "
                f"{num(a['ann_return_%_at_10vol'], 1, True)} & {num(a['max_drawdown_%_at_10vol'], 1, True)} & "
                f"{num(a['turnover_per_year_at_10vol'], 1)} & {num(a['native_avg_exposure'], 2)} \\\\")
        lines.append((SHADE + " " if key == head else "") + line)
    lines.append("\\bottomrule")
    return tab("lcccccc", lines) + note(
        "Sharpe ratios are net of 5 basis points per unit traded. Filter mode: the model switches the momentum trade off when it expects a loss. The headline strategy was chosen on 2012--2018 "
        "(highest net Sharpe ratio among the models using all features in filter mode). "
        "$^{a}$Return, maximum drawdown (DD) and turnover (per year) are shown at a common risk so that strategies are comparable; the Sharpe ratio does not depend on scale. "
        "$^{b}$Average gross exposure, as a share of capital, before rescaling.")


def table_sharpe_tests() -> str:
    t = read("sharpe_tests_test")
    names = {
        "PRIMARY: headline PCWF minus plain momentum": bold("H2: headline $-$ plain momentum"),
        "headline PCWF minus crowding rule": "Headline $-$ crowding rule",
        "headline PCWF minus headline model on prices only": "Headline $-$ same model, prices only",
        "headline PCWF minus headline model with positioning only": "Headline $-$ same model, prices + positioning",
        "headline PCWF minus headline model with weather only": "Headline $-$ same model, prices + weather",
        "headline PCWF minus headline model with currencies only": "Headline $-$ same model, prices + currencies",
        "headline model with weather in time (PCWFT) minus headline PCWF": "Same model with weather in time $-$ headline",
        "headline model with weather and weather in time (PWT) minus weather only (PW)": "Prices + weather + weather in time $-$ prices + weather",
        "plain momentum minus buy and hold": "Plain momentum $-$ buy and hold",
        "headline PCWF: Sharpe level (null: zero)": "Headline Sharpe ratio itself (null: zero)",
    }
    lines = ["\\toprule", "Comparison (net Sharpe ratios, 2019--2026) & Difference & 95\\% interval & $p$ \\\\", "\\midrule"]
    for _, r in t.iterrows():
        lines.append(f"{names.get(r['comparison'], r['comparison'])} & {num(r['estimate'], 2, True)} & {ci(r['ci_low'], r['ci_high'], 2)} & {pval(r['p_value'])} \\\\")
    lines.append("\\bottomrule")
    return tab("lccc", lines) + note(
        f"Circular block bootstrap, {cfg.BOOTSTRAP_BLOCK}-week blocks, 5,000 draws, weeks resampled with all the commodities together; $p$ two-sided from the centred bootstrap. "
        f"{len(t)} comparisons are reported; the first is the main test (H2).")


def table_cells() -> str:
    c = read("interaction_cells")
    pick = chosen_cell()
    lines = ["\\toprule",
             " & \\multicolumn{3}{c}{Weather shock of the past 13 weeks} \\\\", "\\cmidrule(lr){2-4}",
             "Crowding with the trend & Calm & Moderate & Severe \\\\", "\\midrule"]
    for lev in ["low", "medium", "high"]:
        cells = []
        for w in ["calm", "moderate", "severe"]:
            a = c[(c["period"] == "development") & (c["crowding"] == lev) & (c["weather"] == w)].iloc[0]
            b = c[(c["period"] == "test") & (c["crowding"] == lev) & (c["weather"] == w)].iloc[0]
            s = f"{pct(a['hit_rate'])} $\\to$ {pct(b['hit_rate'])}"
            cells.append(bold(s) if (lev, w) == pick else s)
        lines.append(f"{lev.capitalize()} & " + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    n = c.groupby("period")["n"].agg(["min", "max"])
    return tab("lccc", lines) + note(
        "Share of momentum trades that make money over the next four weeks (hit rate, \\%), 2012--2018 $\\to$ 2019--2026. "
        f"Cell sizes: {int(n.loc['development', 'min'])}--{int(n.loc['development', 'max'])} trades (2012--2018) and "
        f"{int(n.loc['test', 'min'])}--{int(n.loc['test', 'max'])} (2019--2026). Tercile cut-offs of crowding and weather shock "
        "use data up to 2018 only. Bold: the cell chosen on 2012--2018 (lowest hit rate).")


def table_interaction() -> str:
    t = read("interaction_test").set_index("statistic")
    cells = read("interaction_cells")
    s = read("interaction_strategy").set_index("period")
    dev_key = [k for k in t.index if k.endswith("development years")][0]
    test_key = [k for k in t.index if "TEST years (one-sided p)" in k][0]
    in_test = t.loc["Hit rate in the chosen cell, test years"]
    out_test = t.loc["Hit rate in all other cells, test years"]
    lev, wx = chosen_cell()
    dv = cells[(cells["period"] == "development") & (cells["crowding"] == lev) & (cells["weather"] == wx)].iloc[0]
    gap_dev, gap_te = t.loc[dev_key], t.loc[test_key]
    out_dev = dv["hit_rate"] - gap_dev["estimate"]
    tx = read("interaction_test")
    shift_p = tx[tx["statistic"].str.startswith("Chance of a worst cell")]["p_value"].iloc[0]
    lines = ["\\toprule", "& 2012--2018 (selection) & 2019--2026 (test) \\\\", "\\midrule",
             f"Trades in the cell & {int(gap_dev['n'])} & {int(gap_te['n'])} \\\\",
             f"Hit rate in the cell, \\% & {pct(dv['hit_rate'])} {ci(100 * dv['ci_low'], 100 * dv['ci_high'], 1)} & "
             f"{pct(in_test['estimate'])} {ci(100 * in_test['ci_low'], 100 * in_test['ci_high'], 1)} \\\\",
             f"Hit rate in all other trades, \\% & {pct(out_dev)} & {pct(out_test['estimate'])} {ci(100 * out_test['ci_low'], 100 * out_test['ci_high'], 1)} \\\\",
             SHADE + f" {bold('Gap, percentage points')} & {bold(num(100 * gap_dev['estimate'], 1))} {ci(100 * gap_dev['ci_low'], 100 * gap_dev['ci_high'], 1)} & "
             f"{bold(num(100 * gap_te['estimate'], 1))} {ci(100 * gap_te['ci_low'], 100 * gap_te['ci_high'], 1)} \\\\",
             f"$p$-value of the gap & {pval(gap_dev['p_value'])} & {pval(gap_te['p_value'])} (one-sided) \\\\",
             "\\midrule",
             f"Net Sharpe, plain momentum & {num(s.loc['development', 'sharpe_momentum'], 2, True)} & {num(s.loc['test', 'sharpe_momentum'], 2, True)} \\\\",
             f"Net Sharpe, momentum skipping the cell & {num(s.loc['development', 'sharpe_skip_cell'], 2, True)} & {num(s.loc['test', 'sharpe_skip_cell'], 2, True)} \\\\",
             f"Difference & {num(s.loc['development', 'difference'], 2, True)} {ci(s.loc['development', 'ci_low'], s.loc['development', 'ci_high'], 2)} & "
             f"{num(s.loc['test', 'difference'], 2, True)} {ci(s.loc['test', 'ci_low'], s.loc['test', 'ci_high'], 2)} \\\\",
             f"$p$-value of the difference & {pval(s.loc['development', 'p_value'])} & {pval(s.loc['test', 'p_value'])} \\\\",
             "\\bottomrule"]
    return tab("lcc", lines) + note(
        f"The cell is ``{lev} crowding with the trend, {wx} weather shock''. Intervals are 95\\% block-bootstrap intervals "
        f"(for the hit rates, over weeks). In 2012--2018 the gap is a selection effect by construction; "
        f"the time-shift test finds that the lowest of nine cells would be this low by chance in {100 * shift_p:.1f}\\% of draws. "
        "The test-years column is the replication.")


def table_structured() -> str:
    a = read("structured_auc").set_index(["period", "fset"])["auc"]
    t = read("structured_auc_tests").set_index(["period", "comparison"])
    lines = ["\\toprule",
             " & \\multicolumn{3}{c}{AUC} & \\multicolumn{2}{c}{Difference (95\\% interval)} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
             "Years & P & PCWF & PS & PS $-$ P & PS $-$ PCWF \\\\", "\\midrule"]
    for period, label in (("development", "2012--2018"), ("test", "2019--2026")):
        d1, d2 = t.loc[(period, "PS minus P")], t.loc[(period, "PS minus PCWF")]
        lines.append(f"{label} & {num(a[(period, 'P')])} & {num(a[(period, 'PCWF')])} & {num(a[(period, 'PS')])} & "
                     f"{num(d1['auc_diff'], 3, True)} {ci(d1['ci_low'], d1['ci_high'])} & "
                     f"{num(d2['auc_diff'], 3, True)} {ci(d2['ci_low'], d2['ci_high'])} \\\\")
    lines.append("\\bottomrule")
    return tab("lccccc", lines) + note(
        "PS = prices plus the nine crowding $\\times$ weather cells, in a logit; PCWF and P are the all-features and prices-only logits of Table~\\ref{tab:auc}. "
        "The cells were first seen on 2012--2018, so the 2012--2018 row is partly in-sample by design. "
        "Intervals: 95\\% block bootstrap.")


def table_importance() -> str:
    d = read("importance_summary")
    names = {("logit", "prices"): ("Logit, all features", "Prices"),
             ("logit", "positioning"): ("", "Positioning"),
             ("logit", "weather"): ("", "Weather and climate"),
             ("logit", "weather in time"): ("", "Weather in time"),
             ("logit", "currencies"): ("", "Currencies"),
             ("hgb", "prices"): ("Boosting, all features", "Prices"),
             ("hgb", "positioning"): ("", "Positioning"),
             ("hgb", "weather"): ("", "Weather and climate"),
             ("hgb", "weather in time"): ("", "Weather in time"),
             ("hgb", "currencies"): ("", "Currencies"),
             ("structured", "prices"): ("Structured logit", "Prices"),
             ("structured", "crowding x weather"): ("", "Crowding $\\times$ weather cells")}
    lines = ["\\toprule",
             " & & \\multicolumn{3}{c}{Mean AUC lost when shuffled} & Years with \\\\",
             "\\cmidrule(lr){3-5}",
             "Model & Feature group & 2012--2026 & 2012--2018 & 2019--2026 & a loss (\\%) \\\\", "\\midrule"]
    first = True
    for key, (mname, gname) in names.items():
        r = d[(d["model"] == key[0]) & (d["group"] == key[1])].iloc[0]
        if mname and not first:
            lines.append("\\addlinespace")
        first = False
        lines.append(f"{mname} & {gname} & {num(r['mean_auc_drop'], 3, True)} & {num(r['mean_auc_drop_development'], 3, True)} & "
                     f"{num(r['mean_auc_drop_test'], 3, True)} & {num(100 * r['share_of_years_positive'], 0)} \\\\")
    lines.append("\\bottomrule")
    return tab("llcccc", lines) + note(
        "Permutation importance: in each test year the values of one feature group are shuffled across rows (10 repeats) and the fall in AUC is recorded. "
        "A positive number means the group helps the forecast; a negative number means shuffling it \\emph{improved} the forecast. "
        "Fifteen test years (2012--2026); percentages are shares of years with a positive loss.")


def table_sample_size() -> str:
    r = read("sample_size_rows_needed")
    names = [("ridge", "Ridge"), ("lasso", "Lasso"), ("logit", "Logit"), ("hgb", "Boosting"),
             ("gp", "Gaussian process$^{\\dagger}$"), ("structured", "Logit told the hypothesis")]

    def rows_txt(x):
        return "not reached" if _missing(x) else f"{int(x):,}".replace(",", "{,}")

    lines = ["\\toprule",
             " & \\multicolumn{3}{c}{Pattern of the size seen in 2012--2018} & \\multicolumn{2}{c}{Pattern twice as large} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
             "Model & Rows for half & \\% at 2,000 & \\% at 16,000 & Rows for half & \\% at 2,000 \\\\", "\\midrule"]
    for key, label in names:
        a = r[(r["model"] == key) & (r["effect"] == 1.0)].iloc[0]
        b = r[(r["model"] == key) & (r["effect"] == 2.0)].iloc[0]
        s16 = "--" if _missing(a["share_at_16000"]) else num(100 * a["share_at_16000"], 0)
        extra = SHADE + " " if key == "structured" else ""
        lines.append(f"{extra}{label} & {rows_txt(a['rows_needed'])} & {num(100 * a['share_at_2000'], 0)} & {s16} & "
                     f"{rows_txt(b['rows_needed'])} & {num(100 * b['share_at_2000'], 0)} \\\\")
    lines.append("\\bottomrule")
    return tab("lccccc", lines) + note(
        "Simulated world with two effect cells (hit rates about 39\\% and 57\\% against 51\\% elsewhere). ``Rows for half'': smallest training size "
        "(of 500, 1,000, 2,000, 4,000, 8,000, 16,000) at which the model captures at least half of the AUC edge of the best possible forecast; "
        "``\\% at $n$'': share of that edge captured with $n$ rows (average of 12 simulated worlds). "
        "$^{\\dagger}$The Gaussian process was run only up to 2,000 rows, since its cost grows with the cube of the sample size.")


def table_power() -> str:
    d = read("power_analysis")
    lines = ["\\toprule",
             "Planted effect & Fake worlds & Mean AUC gain (PCWF $-$ P) & H1 test detects it (\\%) & Momentum hit rate (\\%) & Momentum Sharpe \\\\",
             "\\midrule"]
    for _, r in d.iterrows():
        label = "0 (no effect)" if r["strength"] == 0 else f"{r['strength']:g}"
        lines.append(f"{label} & {int(r['worlds'])} & {num(r['mean_auc_gain'], 3, True)} & {num(100 * r['detection_rate'], 1)} & "
                     f"{num(100 * r['momentum_hit_rate'], 1)} & {num(r['momentum_sharpe'], 2, True)} \\\\")
    lines.append("\\bottomrule")
    return tab("lccccc", lines) + note(
        "Each fake world has the calendar, size and structure of the real study; the effect planted is a crowding reversal plus a weather amplifier "
        "(not the cell found in the data). ``Detects'': the 95\\% interval of the AUC gain of the logit with all features over prices only lies above zero. "
        "In the world without an effect the test should detect something in at most 5\\% of worlds.")


def _span(lo: float, hi: float) -> str:
    """'16,000' when both ends agree, '2,800--8,600' otherwise."""
    lo, hi = int(round(lo)), int(round(hi))
    return f"{lo:,}" if lo == hi else f"{lo:,}--{hi:,}"


def _time_row() -> list[str]:
    """H3 of the summary: does weather that knows the calendar and has a memory add to the weather anomalies alone?"""
    try:
        t = read("auc_difference_tests_test")
        r = t[(t["comparison"] == f"{cfg.TIME_SET} minus {cfg.TIME_BASE_SET}") & (t["model"] == "logit")].iloc[0]
        verdict = "Supported" if (r["ci_low"] > 0 and r["p_holm_time"] < 0.05) else "Not supported"
        return [f"{bold('H3')} Does weather add skill once it knows the crop calendar and is remembered for 26 and 52 weeks? & "
                f"Logit: {num(r['auc_diff'], 3)} {ci(r['ci_low'], r['ci_high'])} & {bold(verdict)} \\\\"]
    except (FileNotFoundError, IndexError, KeyError):
        return []


def _optional_rows() -> list[str]:
    """Rows of the summary that need the daily and regional studies; left out (not faked) when those were not run."""
    rows = []
    try:
        d = read("daily_auc_difference_tests_test")
        d = d[(d["comparison"] == "PCWF minus P") & (d["model"] == "logit")].iloc[0]
        d_v = "Supported" if (d["ci_low"] > 0 and d["p_holm_primary"] < 0.05) else "Not supported"
        rows.append(f"{bold('D1')} Same question with one row per trading day and a one-week label & "
                    f"Logit: {num(d['auc_diff'], 3)} {ci(d['ci_low'], d['ci_high'])} & {bold(d_v)} \\\\")
    except (FileNotFoundError, IndexError, KeyError):
        pass
    try:
        m = read("daily_sharpe_tests_test")
        m = m[m["comparison"] == "headline minus plain momentum"].iloc[0]
        m_v = "Supported" if m["ci_low"] > 0 else "Not supported"
        rows.append(f"{bold('D2')} Same question for the money: does the daily machine-learning strategy beat plain momentum? & "
                    f"Net Sharpe difference {num(m['estimate'], 2)} {ci(m['ci_low'], m['ci_high'], 2)} & {bold(m_v)} \\\\")
    except (FileNotFoundError, IndexError, KeyError):
        pass
    try:
        d3 = read("daily_auc_difference_tests_test")
        d3 = d3[(d3["comparison"] == f"{cfg.TIME_SET} minus {cfg.TIME_BASE_SET}") & (d3["model"] == "logit")].iloc[0]
        d3_v = "Supported" if (d3["ci_low"] > 0 and d3["p_holm_time"] < 0.05) else "Not supported"
        rows.append(f"{bold('D3')} Same question as H3 with one row per trading day and a one-week label & "
                    f"Logit: {num(d3['auc_diff'], 3)} {ci(d3['ci_low'], d3['ci_high'])} & {bold(d3_v)} \\\\")
    except (FileNotFoundError, IndexError, KeyError):
        pass
    try:
        r = read("regions_replication").iloc[0]
        rows.append(f"{bold('A1')} Does the weather of any single growing region matter? & "
                    f"{int(r['significant_after_holm_5pct'])} of {int(r['tests_all_years'])} region $\\times$ variable tests survive the Holm correction "
                    f"({int(r['significant_unadjusted_5pct'])} are significant before it; {num(r['expected_false_positives_unadjusted'], 1)} are expected by chance alone) & "
                    f"{bold('Supported' if r['significant_after_holm_5pct'] > 0 else 'Not supported')} (exploratory) \\\\")
    except (FileNotFoundError, IndexError, KeyError):
        pass
    return rows


def table_priced() -> str:
    """Is weather already in the price? (studies/priced_in.py): mean absolute rank correlation by link against the time-shift null."""
    t = read("priced_in_summary")
    lines = ["\\toprule",
             "Weather window & Compared with the return of\\ldots & Mean $|\\rho|$ & Null median & Null 95th pct. & $p$ (time shift) & Past minus next 4 weeks \\\\",
             "\\midrule"]
    for n, k in enumerate(sorted(t["window_weeks"].unique())):
        sub = t[t["window_weeks"] == k]
        diff = sub[sub["link"].str.contains("minus")].iloc[0]
        for _, r in sub[~sub["link"].str.contains("minus")].iterrows():
            last = f"{num(diff['mean_abs_rho'], 3, True)} {ci(diff['ci_low'], diff['ci_high'])}" if r["link"] == "next 4 weeks" else ""
            label = f"the same {int(k)} weeks" if r["link"].startswith("past") else f"the {r['link']}"
            lines.append(f"{str(int(k)) + ' weeks' if r['link'].startswith('past') else ''} & {label} & {num(r['mean_abs_rho'], 3)} & {num(r['null_median'], 3)} & "
                         f"{num(r['null_p95'], 3)} & {num(r['p_shift'], 2)} & {last} \\\\")
        if n < t["window_weeks"].nunique() - 1:
            lines.append("\\addlinespace")
    lines.append("\\bottomrule")
    return tab("llccccc", lines) + note(
        "Spearman rank correlation between the weather anomaly of a commodity (rain, temperature or water balance, averaged over its growing regions) "
        "and its volatility-scaled return; seven commodities $\\times$ three variables = 21 pairs, averaged in absolute value. "
        "Null: the weather series is shifted against the returns by a random number of weeks (52 or more, in a circle; 500 shifts); $p$ is the share of shifts "
        "with a mean $|\\rho|$ at least as large. Interval of the difference: 95\\% circular block bootstrap (13-week blocks, 2{,}000 draws).")


def _auc_tests(variant: str | None = None) -> pd.DataFrame:
    """The AUC difference tests of the main run (variant None) or of a robustness run."""
    path = cfg.TABLE_DIR / "auc_difference_tests_test.csv" if variant is None else cfg.RESULTS_DIR.parent / "robustness" / variant / "tables" / "auc_difference_tests_test.csv"
    if variant is not None and not path.exists():
        path = cfg.results_dir(variant) / "tables" / "auc_difference_tests_test.csv"
    return pd.read_csv(path)


_MODEL_NAMES = {"ridge": "Ridge", "lasso": "Lasso", "logit": "Logit", "hgb": "Boosting", "gp": "Gaussian process", "lstm": "LSTM"}


def table_sources() -> str:
    """One information source at a time: what each adds to prices alone (main run, six models)."""
    t = _auc_tests()
    cols = [("PC minus P", "Positioning (PC $-$ P)"), ("PW minus P", "Weather (PW $-$ P)"), ("PF minus P", "Currencies (PF $-$ P)"), ("PCWF minus P", "All (PCWF $-$ P)")]
    lines = ["\\toprule", "Model & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for m in ["ridge", "lasso", "logit", "hgb", "gp", "lstm"]:
        cells = []
        for key, _ in cols:
            r = t[(t["model"] == m) & (t["comparison"] == key)]
            cells.append("--" if r.empty else f"{num(r['auc_diff'].iloc[0], 3, True)} {ci(r['ci_low'].iloc[0], r['ci_high'].iloc[0])}")
        lines.append(f"{_MODEL_NAMES[m]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    return tab("lcccc", lines) + note(
        "Change in out-of-sample AUC (2019--2026) when one source is added to the price features, with 95\\% block-bootstrap intervals. "
        "Only the last column is the test H1; the others are secondary comparisons and are not adjusted for multiple testing. "
        "Lasso sets all positioning coefficients to zero in most fits, so its first column is close to zero by construction.")


def table_robust() -> str:
    """The same questions with NASA POWER weather, with three soft commodities only, and with a 13-week label (robustness runs)."""
    variants = [("nasa", "NASA POWER weather instead of ERA5 (seven commodities, 4-week label)"),
                ("softs3", "Cocoa, coffee and sugar only (4-week label)"),
                ("h13", "13-week label (seven commodities, ERA5)")]
    cols = [("PC minus P", "PC $-$ P"), ("PCWF minus P", "H1: PCWF $-$ P"), ("PWT minus PW", "H3: PWT $-$ PW")]
    lines = ["\\toprule", "Model & " + " & ".join(c[1] for c in cols) + " \\\\"]
    for v, title in variants:
        try:
            t = _auc_tests(v)
        except FileNotFoundError:
            continue
        lines += ["\\midrule", f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\"]
        for m in ["ridge", "lasso", "logit", "hgb"]:
            cells = []
            for key, _ in cols:
                r = t[(t["model"] == m) & (t["comparison"] == key)]
                cells.append("--" if r.empty else f"{num(r['auc_diff'].iloc[0], 3, True)} {ci(r['ci_low'].iloc[0], r['ci_high'].iloc[0])}")
            lines.append(f"{_MODEL_NAMES[m]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    return tab("lccc", lines) + note(
        "Change in out-of-sample AUC (2019--2026) with 95\\% block-bootstrap intervals (13-week blocks; 26-week blocks for the 13-week label). "
        "Each run has its own data and its own fits; only the models that run quickly are included. "
        "Only the H1 and H3 columns are tests; the first column is a secondary comparison.")


def table_strategies() -> str:
    """Every machine-learning strategy of the test years (6 models x 7 feature sets x 2 modes): net Sharpe ratio, filter / signed."""
    t = read("performance_test_all_models").rename(columns={"Unnamed: 0": "strategy"})
    t = t[t["strategy"].str.count(r"\|") == 2].copy()
    t[["model", "fset", "mode"]] = t["strategy"].str.split("|", expand=True)
    sets = [f for f in ["P", "PC", "PW", "PF", "PCWF", "PWT", "PCWFT"] if f in set(t["fset"])]
    lines = ["\\toprule", "Model & " + " & ".join(sets) + " & Mean \\\\", "\\midrule"]
    for m in ["ridge", "lasso", "logit", "hgb", "gp", "lstm"]:
        cells = []
        for f in sets:
            a = t[(t["model"] == m) & (t["fset"] == f)].set_index("mode")["sharpe_net"]
            cell = f"{num(a.get('filter'), 2)} / {num(a.get('signed'), 2)}"
            cells.append(bold(cell) if (m, f) == ("gp", "PCWF") else cell)
        lines.append(f"{_MODEL_NAMES[m]} & " + " & ".join(cells) + f" & {num(t[t['model'] == m]['sharpe_net'].mean(), 2)} \\\\")
    lines.append("\\midrule")
    lines.append("Mean & " + " & ".join(num(t[t["fset"] == f]["sharpe_net"].mean(), 2) for f in sets) + f" & {num(t['sharpe_net'].mean(), 2)} \\\\")
    lines.append("\\bottomrule")
    return ("\\begingroup\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\n" + tab("l" + "c" * (len(sets) + 1), lines) + "\\endgroup\n"
            + note("Net Sharpe ratio in 2019--2026 (5 basis points per unit traded), filter mode / signed mode. Bold: the headline strategy, chosen on 2012--2018. "
                   "Plain momentum: " + num(read("performance_test").set_index(read("performance_test").columns[0]).loc["momentum", "sharpe_net"], 2) +
                   "; buy and hold: " + num(read("performance_test").set_index(read("performance_test").columns[0]).loc["buy_hold", "sharpe_net"], 2) +
                   ". The mean averages the filter and signed strategies of the row or column."))


def table_summary() -> str:
    t = read("auc_difference_tests_test")
    lg = t[(t["comparison"] == "PCWF minus P") & (t["model"] == "logit")].iloc[0]
    sh = read("sharpe_tests_test").iloc[0]
    it = read("interaction_test")
    gap = it[it["statistic"].str.contains("TEST years")].iloc[0]
    sk = read("interaction_strategy").set_index("period").loc["test"]
    sa = read("structured_auc_tests").set_index(["period", "comparison"]).loc[("test", "PS minus P")]
    pw = read("power_analysis")
    pw = pw[pw["strength"] > 0]
    rn = read("sample_size_rows_needed")
    flex = rn[(rn["effect"] == 1.0) & rn["model"].isin(["ridge", "lasso", "logit", "hgb"])]["rows_needed"]
    cells = read("interaction_cells")
    lev, wx = chosen_cell()
    hr_in = cells[(cells["period"] == "test") & (cells["crowding"] == lev) & (cells["weather"] == wx)].iloc[0]
    hr_out = it[it["statistic"].str.startswith("Hit rate in all other cells, test")].iloc[0]["estimate"]
    try:                                             # real training size: rows and independent windows (stacking.py)
        from ada.studies.stacking import training_bands
        bands = training_bands()
    except Exception:                                # noqa: BLE001  (tables must still build without the stacking study)
        bands = None
    size_txt = (f"about {_span(*bands['nominal'])} rows but only "
                f"{_span(*bands['effective'])} independent windows" if bands
                else "about 1,300--4,200")
    # Verdicts follow mechanically from the intervals, so they cannot disagree with the numbers.
    supported = lambda lo: "Supported" if lo > 0 else "Not supported"                                   # noqa: E731
    # H1: the interval must lie above zero AND the Holm p-value over the models must be below 5%.
    h1_v = "Supported" if (lg["ci_low"] > 0 and lg["p_holm_primary"] < 0.05) else "Not supported"
    h2_v = supported(sh["ci_low"])
    e1_v = "Replicates" if (gap["ci_high"] < 0) else "Does not replicate"
    skip_v = "Significant gain" if sk["ci_low"] > 0 else "Small, not significant"
    e2_v = "Gain out of sample" if sa["ci_low"] > 0 else "No gain out of sample"
    power_v = "Adequate power" if pw["detection_rate"].min() >= 0.8 else "Low power"
    n_models = t[t["comparison"] == "PCWF minus P"]["model"].nunique()          # six; five when PyTorch is not installed
    allneg = (f"negative for all {n_models} models" if (t[t["comparison"] == "PCWF minus P"]["auc_diff"] < 0).all()
              else "mixed signs across models")
    lines = ["\\toprule", "Question & Result (2019--2026) & Verdict \\\\", "\\midrule",
             f"{bold('H1')} Do positioning, weather and currencies raise the AUC of a forecast made from prices? & "
             f"Logit: {num(lg['auc_diff'], 3)} {ci(lg['ci_low'], lg['ci_high'])}; {allneg} & {bold(h1_v)} \\\\",
             f"{bold('H2')} Does the machine-learning strategy beat plain momentum? & "
             f"Net Sharpe difference {num(sh['estimate'], 2)} {ci(sh['ci_low'], sh['ci_high'], 2)} & {bold(h2_v)} \\\\",
             ] + _time_row() + _optional_rows() + [
             "\\midrule",
             f"{bold('E1')} Does momentum fail in the crowding $\\times$ weather cell chosen on 2012--2018 ({lev} crowding, {wx} weather)? & "
             f"Hit rate {pct(hr_in['hit_rate'])}\\% against {pct(hr_out)}\\% elsewhere; gap {num(100 * gap['estimate'], 1)} points {ci(100 * gap['ci_low'], 100 * gap['ci_high'], 1)} & {bold(e1_v)} (exploratory) \\\\",
             f"{bold('E1')} Does skipping that cell pay? & Net Sharpe difference {num(sk['difference'], 2)} {ci(sk['ci_low'], sk['ci_high'], 2)} & {skip_v} \\\\",
             f"{bold('E2')} Does a model told about the cells beat prices only? & "
             f"AUC difference {num(sa['auc_diff'], 3)} {ci(sa['ci_low'], sa['ci_high'])} & {e2_v} \\\\",
             f"{bold('E3')} Why do the flexible models miss the pattern? & "
             f"They need {_span(flex.min(), flex.max())} rows to capture half of its edge; the study has {size_txt} & Too little data \\\\".replace(",", "{,}"),
             f"{bold('E3')} What can the H1 test detect? & "
             f"Planted effects found in {num(100 * pw['detection_rate'].min(), 1)}--{num(100 * pw['detection_rate'].max(), 1)}\\% of fake worlds & {power_v} \\\\",
             "\\bottomrule"]
    return ("\\begin{tabularx}{\\linewidth}{@{}>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}p{2.6cm}@{}}\n"
            + "\n".join(lines) + "\n\\end{tabularx}\n"
            + note("H = tests of the forecasts and of the strategy, D = the same with daily data, A = regional attribution, E = exploratory analysis. "
                   "Intervals are 95\\% block-bootstrap intervals; ``Not supported'' means that the interval includes zero (and, for families of tests, that the Holm-adjusted $p$ exceeds 5\\%)."))


def table_daily() -> str:
    q = read("daily_forecast_quality_test")
    t = read("daily_auc_difference_tests_test")
    t = t[t["comparison"] == "PCWF minus P"].set_index("model")
    e = read("daily_effective_sample")
    lines = ["\\toprule",
             " & \\multicolumn{5}{c}{AUC by feature set} & \\multicolumn{3}{c}{H1 (daily): PCWF minus P} \\\\",
             "\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}",
             "Model & P & PC & PW & PF & PCWF & $\\Delta$AUC & 95\\% interval & $p$ \\\\", "\\midrule"]
    for m in [m for m in MODEL_ORDER if m in set(q["model"]) and m in t.index]:
        row = q[q["model"] == m].set_index("fset")["auc"]
        best = row.round(3).max()
        cells = [bold(num(row[f])) if round(row[f], 3) == best else num(row[f]) for f in FSETS]
        r = t.loc[m]
        lines.append(f"{MODEL_NAMES[m]} & " + " & ".join(cells) +
                     f" & {num(r['auc_diff'], 3, True)} & {ci(r['ci_low'], r['ci_high'])} & {pval(r['p_value'])} \\\\")
    lines.append("\\bottomrule")
    last = e.iloc[-1]
    return tab("lccccccc" + "c", lines) + note(
        f"One row per trading day, label = the next {cfg.DAILY_LABEL_DAYS} trading days; test years {cfg.TEST_YEARS[0]}--{cfg.TEST_YEARS[-1]} "
        f"({int(q['n'].max()):,} labelled trades). The {int(last['nominal_rows']):,} labelled rows are worth about "
        f"{int(round(last['effective_rows'])):,} independent observations (average uniqueness {num(last['mean_uniqueness'], 2)}). "
        f"Intervals: 95\\% circular block bootstrap ({cfg.DAILY_BOOTSTRAP_BLOCK}-day blocks).".replace(",", "{,}"))


def table_regions() -> str:
    t = read("regions_attribution")
    t = t[t["period"] == "all years"].dropna(subset=["gap"]).sort_values("p_value").head(10)
    lines = ["\\toprule", "Region & Weather variable & Shock weeks & Hit rate in shock weeks (\\%) & Other weeks (\\%) & Gap (points) & $p$ & Holm $p$ \\\\", "\\midrule"]
    for _, r in t.iterrows():
        lines.append(f"{region_label(r['region'])} & {r['variable']} & {int(r['n_shock'])} & {num(100 * r['hit_shock'], 1)} & "
                     f"{num(100 * r['hit_other'], 1)} & {num(100 * r['gap'], 1, True)} & {pval(r['p_value'])} & {pval(r['p_holm'])} \\\\")
    lines.append("\\bottomrule")
    return tab("llcccccc", lines) + note(
        "The ten smallest $p$-values among all region $\\times$ variable tests (all years). A shock week has a 13-week anomaly of at least "
        "one standard deviation in either direction. Holm: adjusted for the whole family of tests; read it, not the raw $p$.")


def table_groups() -> str:
    g = read("forecast_by_group_test")
    lines = ["\\toprule", "Model & Feature set & " + " & ".join(g["group"].unique()) + " \\\\", "\\midrule"]
    for (m, f), d in g.groupby(["model", "fset"], sort=False):
        lines.append(f"{MODEL_NAMES.get(m, m)} & {f} & " + " & ".join(num(d.set_index('group').loc[x, 'auc']) for x in g["group"].unique()) + " \\\\")
    lines.append("\\bottomrule")
    return tab("ll" + "c" * g["group"].nunique(), lines) + note("Out-of-sample AUC in the test years by group of commodities.")


TABLES = {
    "tab_summary": table_summary, "tab_dataset": table_dataset, "tab_auc": table_auc, "tab_time": table_time, "tab_time_daily": table_time_daily, "tab_calendar": table_calendar, "tab_frost": table_frost,
    "tab_performance": table_performance, "tab_sharpe_tests": table_sharpe_tests,
    "tab_cells": table_cells, "tab_interaction": table_interaction, "tab_structured": table_structured,
    "tab_importance": table_importance, "tab_sample_size": table_sample_size, "tab_power": table_power,
    "tab_daily": table_daily, "tab_regions": table_regions, "tab_groups": table_groups, "tab_priced": table_priced,
    "tab_sources": table_sources, "tab_robust": table_robust, "tab_strategies": table_strategies,
}


def write_all(out: Path = OUT_DEFAULT) -> None:
    """Write every LaTeX table whose input exists; a table whose input is missing is skipped with a message."""
    for name, fn in TABLES.items():
        try:
            write(out, name, fn())
            print(f"  wrote {out / (name + '.tex')}")
        except FileNotFoundError as exc:
            print(f"  skipped {name}: input missing ({Path(exc.filename).name if exc.filename else exc})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    write_all(parser.parse_args().out)


if __name__ == "__main__":
    main()
