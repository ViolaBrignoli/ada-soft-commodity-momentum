"""
stacking.py
===========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Stage 5 (exploratory): does training on several momentum signals at once help, and how many
independent observations does the project really have?

TWO QUESTIONS, ONE MODULE

1. EFFECTIVE SAMPLE SIZE. Rows are sampled every week but each label looks 4 weeks ahead, so
   neighbouring labels share three of their four weekly returns. Counting rows therefore overstates
   how much independent evidence there is. Following Lopez de Prado (Advances in Financial Machine
   Learning, 2018, ch. 4) the AVERAGE UNIQUENESS of a label is the mean, over the weeks it spans, of
   1 / (number of labels of the same commodity that span that week). The sum of the uniqueness of
   all labels is the effective number of independent observations. With weekly rows and a 4-week
   horizon it is about a quarter of the row count.

2. STACKED SIGNALS. The pre-registered trade follows the 52-week momentum. The same Friday can also be
   judged under 13- and 26-week momentum: the side of the trade changes, so the label changes, while
   crowding and weather are the same. The stacked regime trains each model on all three trades
   (about three times the rows, plus one feature giving the lookback) and then scores ONLY the 52-week
   trades of the test year, so test rows, labels and tests are identical to the primary regime. The
   comparison is a paired out-of-sample AUC difference, block-bootstrapped over weeks.

   Stacking multiplies the rows, not the independent price windows: all three trades of a commodity
   cover the same 4-week return, so by the uniqueness measure above their effective sample size is
   the same as that of the 52-week trade alone. What it can add is a regularising signal (the model
   sees how the same crowding and weather conditions play out for trades of different horizons). The
   stacked regime is therefore reported as an ablation of the training design, never as "three times
   the data".

STATUS. Exploratory, like the other studies. The pre-registered tests (stage 4) do not depend on it. Nothing
here is tuned on the test years.

Run:   python -m ada.studies.stacking                  # everything (needs predictions.csv and predictions_stacked.csv)
       python -m ada.studies.stacking --effective-only # only the effective-sample-size table and figure
Needs: data/processed/<variant>/dataset.csv and dataset_stacked.csv (stage 2); data/processed/<variant>/predictions.csv
       (stage 3); predictions_stacked.csv (python -m ada.forecast.walkforward --regime stacked)
Writes: results/tables/effective_sample.*, stacking_auc_test.*, stacking_h1_tests.*, stacking_sharpe_tests.*,
        results/figures/fig_stacking.*
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ada import config as cfg
from ada.evaluate import evaluation as ev
from ada.prep import features
from ada.report import plotting as pl
from ada.evaluate import strategies as st
from ada.report.report import save_table

DEV_START, DEV_END = f"{cfg.DEV_YEARS[0]}-01-01", f"{cfg.DEV_YEARS[-1]}-12-31"
TEST_START = cfg.TEST_START
H1_PAIRS = [("PC", "P"), ("PW", "P"), ("PF", "P"), ("PCWF", "P")]


# ---------------------------------------------------------------------------
# 1. Effective sample size
# ---------------------------------------------------------------------------

def average_uniqueness(ds: pd.DataFrame) -> pd.Series:
    """
    Average uniqueness of every labelled row (Lopez de Prado 2018, ch. 4).

    A row dated d with label end t1 spans the weekly returns of the weeks after d up to t1. For each
    commodity, the concurrency of a week is the number of labelled rows that span it. The uniqueness
    of a row is the mean of 1 / concurrency over the weeks it spans. Rows of different commodities
    never share a return, so each commodity has its own concurrency. In a stacked dataset the
    commodity is `base_asset`, so the three trades of one Friday count as overlapping (they are).
    """
    d = ds.reset_index()
    key = "base_asset" if "base_asset" in d.columns else "asset"
    out = pd.Series(np.nan, index=ds.index)
    first = d["date"].min()
    for _, g in d[d["y"].notna()].groupby(key):
        start = ((g["date"] - first).dt.days // 7).to_numpy()
        span = np.maximum(1, np.rint((pd.to_datetime(g["t1"]) - g["date"]).dt.days / 7).astype(int).to_numpy())
        conc = np.zeros(start.max() + span.max() + 2)
        for s, h in zip(start, span):                       # weeks s+1 ... s+h
            conc[s + 1:s + h + 1] += 1
        inv = np.divide(1.0, conc, out=np.zeros_like(conc), where=conc > 0)
        cum = np.r_[0.0, np.cumsum(inv)]
        uniq = (cum[start + span + 1] - cum[start + 1]) / span
        out.iloc[g.index.to_numpy()] = uniq
    return out


def effective_sample_table(ds: pd.DataFrame, ds_stacked: pd.DataFrame) -> pd.DataFrame:
    """Nominal and effective rows of the primary and the stacked training sets at three moments."""
    moments = {
        f"labels known before {cfg.DEV_YEARS[0]} (first development fit)": f"{cfg.DEV_YEARS[0]}-01-01",
        f"labels known before {cfg.TEST_YEARS[0]} (first test fit)": f"{cfg.TEST_YEARS[0]}-01-01",
        f"labels known before {cfg.TEST_YEARS[-1]} (last test fit)": f"{cfg.TEST_YEARS[-1]}-01-01",
        "all labelled rows": None,
    }
    rows = []
    for regime, data in (("primary (52-week trade)", ds), ("stacked (13/26/52-week trades)", ds_stacked)):
        u = average_uniqueness(data)
        t1 = pd.to_datetime(data["t1"])
        for label, cutoff in moments.items():
            keep = u.notna() & ((t1 < pd.Timestamp(cutoff)) if cutoff else True)
            rows.append({"regime": regime, "training set": label, "nominal_rows": int(keep.sum()),
                         "mean_uniqueness": float(u[keep].mean()), "effective_rows": float(u[keep].sum())})
    return pd.DataFrame(rows).set_index(["regime", "training set"])


def training_bands(table: pd.DataFrame | None = None) -> dict | None:
    """
    Smallest and largest training size of the primary regime over the walk-forward fits, nominal and
    effective: {"nominal": (lo, hi), "effective": (lo, hi)}. None until effective_sample.csv exists.
    Used to shade the size of the real study in fig_sample_size.
    """
    if table is None:
        path = cfg.TABLE_DIR / "effective_sample.csv"
        if not path.exists():
            return None
        table = pd.read_csv(path, index_col=[0, 1])
    sub = table.loc["primary (52-week trade)"]
    sub = sub[sub.index.str.contains("first development fit|last test fit")]
    return {"nominal": (float(sub["nominal_rows"].min()), float(sub["nominal_rows"].max())),
            "effective": (float(sub["effective_rows"].min()), float(sub["effective_rows"].max()))}


# ---------------------------------------------------------------------------
# 2. Stacked regime against the primary regime
# ---------------------------------------------------------------------------

def load_predictions(name: str) -> pd.DataFrame:
    path = cfg.PROCESSED_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create it with:  python -m ada.forecast.walkforward"
            + ("" if name == "predictions.csv" else " --regime stacked"))
    return pd.read_csv(path, parse_dates=["date"]).set_index(["date", "asset"])


def regime_auc_table(ds: pd.DataFrame, primary: pd.DataFrame, stacked: pd.DataFrame, start=None, end=None,
                     draws: int = cfg.AUC_BOOTSTRAP_DRAWS) -> pd.DataFrame:
    """For each (model, feature set): test AUC of both regimes and the paired bootstrap of the difference."""
    rows = []
    both = set(primary["model"]) & set(stacked["model"])        # the stacked regime may have skipped slow models
    shared = set(primary["fset"]) & set(stacked["fset"])        # ... and runs only the core feature sets (no weather in time)
    for (model, fset), _ in primary[primary["model"].isin(both) & primary["fset"].isin(shared)].groupby(["model", "fset"]):
        sel = lambda p: ev.labelled_predictions(p[(p["model"] == model) & (p["fset"] == fset)], ds, start, end)  # noqa: E731
        a, b = sel(stacked), sel(primary)
        d = pd.concat([a["score"].rename("a"), b["score"].rename("b"), b["y"].rename("y")], axis=1, join="inner")
        gap = ev.paired_auc_gap(d, draws=draws)
        rows.append({"model": model, "fset": fset,
                     "auc_primary": roc_auc_score(d["y"], d["b"]), "auc_stacked": roc_auc_score(d["y"], d["a"]),
                     **gap})
    out = pd.DataFrame(rows).set_index(["model", "fset"])
    return out.rename(columns={"auc_diff": "stacked_minus_primary"})


def h1_tests(ds: pd.DataFrame, pred: pd.DataFrame, start=TEST_START, draws: int = cfg.AUC_BOOTSTRAP_DRAWS) -> pd.DataFrame:
    """Does adding crowding and/or weather to prices raise the AUC, model by model (one regime)?"""
    rows = [ev.bootstrap_auc_diff(pred, ds, m, a, b, start=start, draws=draws)
            for m in pred["model"].unique() for a, b in H1_PAIRS]
    out = pd.DataFrame(rows).set_index(["model", "comparison"])
    prim = out.index.get_level_values("comparison") == "PCWF minus P"
    out["p_holm_primary"] = np.nan
    out.loc[prim, "p_holm_primary"] = ev.holm_adjust(out.loc[prim, "p_value"].to_numpy())
    return out


def sharpe_comparison(ds: pd.DataFrame, primary: pd.DataFrame, stacked: pd.DataFrame) -> pd.DataFrame:
    """Net Sharpe (test years) of the benchmarks and of the headline strategy of each regime, with paired tests."""
    s_pri, s_stk = st.all_strategies(ds, primary), st.all_strategies(ds, stacked)
    head_pri = ev.select_headline(s_pri, "PCWF", "filter")           # chosen on development years only
    head_stk = ev.select_headline(s_stk, "PCWF", "filter")
    net = lambda s, k: s[k].loc[TEST_START:, "net"]                 # noqa: E731
    rows = []
    for label, a, b in [
        ("stacked headline minus plain momentum", net(s_stk, head_stk), net(s_pri, "momentum")),
        ("stacked headline minus primary headline", net(s_stk, head_stk), net(s_pri, head_pri)),
        ("primary headline minus plain momentum", net(s_pri, head_pri), net(s_pri, "momentum")),
    ]:
        r = ev.bootstrap_sharpe(a, b)
        r["comparison"] = label
        rows.append(r)
    out = pd.DataFrame(rows).set_index("comparison")
    out["stacked_headline"], out["primary_headline"] = head_stk, head_pri
    return out


# ---------------------------------------------------------------------------

def run(effective_only: bool = False) -> dict:
    ds, ds_st = features.load_dataset(), features.load_stacked_dataset()
    out = {}
    eff = effective_sample_table(ds, ds_st)
    save_table(eff, "effective_sample", "%.2f")
    out["effective"] = eff
    print("\nEffective sample size (Lopez de Prado average uniqueness):")
    print(eff.round(2).to_string())
    if effective_only:
        return out

    primary, stacked = load_predictions("predictions.csv"), load_predictions("predictions_stacked.csv")
    out["auc_test"] = regime_auc_table(ds, primary, stacked, TEST_START)
    out["auc_dev"] = regime_auc_table(ds, primary, stacked, DEV_START, DEV_END)
    save_table(out["auc_test"], "stacking_auc_test", "%.3f")
    save_table(out["auc_dev"], "stacking_auc_dev", "%.3f")
    out["h1_primary"], out["h1_stacked"] = h1_tests(ds, primary), h1_tests(ds, stacked)
    save_table(out["h1_stacked"], "stacking_h1_tests", "%.3f")
    out["sharpe"] = sharpe_comparison(ds, primary, stacked)
    save_table(out["sharpe"], "stacking_sharpe_tests", "%.3f")
    pl.fig_stacking(eff, out["h1_primary"], out["h1_stacked"])
    print("\nStacked minus primary, test-year AUC (paired block bootstrap):")
    print(out["auc_test"].round(3).to_string())
    print(f"\nTables in {cfg.TABLE_DIR}, figure fig_stacking in {cfg.FIG_DIR}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--effective-only", action="store_true",
                        help="only the effective-sample-size table (needs no predictions)")
    run(parser.parse_args().effective_only)


if __name__ == "__main__":
    main()
