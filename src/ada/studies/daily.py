"""
daily.py
========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Stage 5 study (pre-specified in docs/PRESPEC.md): the same question with a ONE-WEEK label and one row per trading day.

THE IDEA. The main analysis judges a momentum trade over 4 weeks, which leaves about 2,000 independent labels for
seven commodities in 26 years. The same trade can be judged over the next 5 trading days: there are then about five
times as many non-overlapping windows, so the machine-learning models get far more independent examples. The price
paid is a noisier question (a one-week return) and features that move slowly (weather, positioning and the El Nino
index change little from day to day). The result is reported next to the weekly one, never instead of it.

HONEST BOOKKEEPING.
  * Consecutive daily rows share 4 of their 5 outcome days, so the rows are NOT independent. The effective number of
    independent observations (average uniqueness, Lopez de Prado 2018, ch. 4) is reported next to the row count, and
    every test uses a circular block bootstrap with blocks of 65 trading days (13 weeks).
  * Training rows whose label reaches into the test year are purged (validation.py works on the label end date t1).
  * Only the four fast models run here (ridge, lasso, logit, boosted trees): the Gaussian process costs O(n^3) and the
    LSTM is slow on 40,000 sequences; both stay in the weekly analysis.

DESIGN (same logic as the weekly stage 4; fixed in advance)
  * H1 (daily): does the full feature set PCWF reach a higher AUC than prices alone, in 2019-2026? One test per
    model (four), Holm-adjusted. The other contrasts (PC, PW, PF against P) are reported as exploratory.
  * H2 (daily): the model with the best net Sharpe on the development years 2012-2018 among the PCWF "filter"
    strategies is the headline; it is compared with plain momentum on 2019-2026.
  * Strategy: the same rule as the weekly one (side x conviction x target volatility / volatility / number of assets),
    run as 5 overlapping daily tranches, 5 basis points per unit traded; Sharpe ratios use 252 days a year.

Run:   PYTHONPATH=src python -m ada.studies.daily            (about 10 minutes; --quick: 200 bootstrap draws, two models)
Needs: data/processed/dataset_daily.csv (python -m ada.prep.daily)
Writes: data/processed/<variant>/predictions_daily.csv, results/tables/daily_*.csv, results/figures/fig_daily_auc.*, fig_daily_cumulative.*
"""

import argparse
import json

import numpy as np
import pandas as pd

from ada import config as cfg
from ada.evaluate import evaluation as ev
from ada.evaluate import strategies as st
from ada.forecast import walkforward
from ada.prep import daily
from ada.report import plotting as pl
from ada.report.report import save_table

DEV_START, DEV_END = f"{cfg.DEV_YEARS[0]}-01-01", f"{cfg.DEV_YEARS[-1]}-12-31"
TEST_START = cfg.TEST_START
PAIRS = [("PC", "P"), ("PW", "P"), ("PF", "P"), ("PCWF", "P"), (cfg.TIME_SET, cfg.TIME_BASE_SET), ("PCWFT", "PCWF")]


# ---------------------------------------------------------------------------
# Effective sample size
# ---------------------------------------------------------------------------

def average_uniqueness_daily(ds: pd.DataFrame) -> pd.Series:
    """
    Average uniqueness of every labelled daily row (Lopez de Prado 2018, ch. 4).

    A row spans the next `horizon_rows` returns of its own asset. The concurrency of a return is the number of labelled
    rows of that asset that span it; the uniqueness of a row is the mean of 1 / concurrency over the returns it spans.
    With a 5-day label and one row per day it is 0.2 in the middle of a series.
    """
    h = int(ds["horizon_rows"].iloc[0])
    out = pd.Series(np.nan, index=ds.index)
    d = ds.reset_index()
    for _, g in d[d["y"].notna()].groupby("asset"):
        # position of each row on the asset's own trading-day calendar (rows can be missing at the start only)
        pos = np.arange(len(g)) if g["date"].is_monotonic_increasing else np.argsort(g["date"].to_numpy())
        conc = np.zeros(len(g) + h + 2)
        for p in pos:
            conc[p + 1:p + h + 1] += 1
        inv = np.divide(1.0, conc, out=np.zeros_like(conc), where=conc > 0)
        cum = np.r_[0.0, np.cumsum(inv)]
        out.iloc[g.index.to_numpy()] = (cum[pos + h + 1] - cum[pos + 1]) / h
    return out


def effective_sample_table(ds: pd.DataFrame) -> pd.DataFrame:
    u = average_uniqueness_daily(ds)
    t1 = pd.to_datetime(ds["t1"])
    rows = []
    for label, cutoff in {f"labels known before {cfg.DEV_YEARS[0]}": f"{cfg.DEV_YEARS[0]}-01-01",
                          f"labels known before {cfg.TEST_YEARS[0]}": f"{cfg.TEST_YEARS[0]}-01-01",
                          f"labels known before {cfg.TEST_YEARS[-1]}": f"{cfg.TEST_YEARS[-1]}-01-01",
                          "all labelled rows": None}.items():
        keep = u.notna() & ((t1 < pd.Timestamp(cutoff)) if cutoff else True)
        rows.append({"training set": label, "nominal_rows": int(keep.sum()), "mean_uniqueness": float(u[keep].mean()),
                     "effective_rows": float(u[keep].sum())})
    return pd.DataFrame(rows).set_index("training set")


# ---------------------------------------------------------------------------
# Strategies on a daily calendar
# ---------------------------------------------------------------------------

def _wide(ds: pd.DataFrame, column: str) -> pd.DataFrame:
    return ds[column].unstack("asset").reindex(columns=cfg.ASSETS).sort_index()


def daily_strategies(ds: pd.DataFrame, pred: pd.DataFrame, cost_bps: float = cfg.COST_BPS) -> dict[str, pd.DataFrame]:
    """Buy-and-hold, plain momentum and every (model, feature set) as a "filter" strategy, with 5 daily tranches."""
    side, vol, ret_next = _wide(ds, "side"), _wide(ds, "vol_26"), _wide(ds, "ret_next")

    def tranches(w: pd.DataFrame) -> pd.DataFrame:
        return w.fillna(0.0).rolling(cfg.DAILY_TRANCHES, min_periods=cfg.DAILY_TRANCHES).mean()

    out = {"buy_hold": st.run_backtest(pd.DataFrame(1.0 / len(cfg.ASSETS), index=ret_next.index, columns=cfg.ASSETS),
                                       ret_next, cost_bps)}
    ones = pd.DataFrame(1.0, index=side.index, columns=cfg.ASSETS)
    out["momentum"] = st.run_backtest(tranches(st.vol_scaled_weights(side, vol, ones)), ret_next, cost_bps)
    for (model, fset), _ in pred.groupby(["model", "fset"]):
        c = ev_conviction(pred, model, fset, side.index)
        out[st.strategy_key(model, fset, "filter")] = st.run_backtest(
            tranches(st.vol_scaled_weights(side, vol, c)), ret_next, cost_bps)
    return out


def ev_conviction(pred: pd.DataFrame, model: str, fset: str, index: pd.Index) -> pd.DataFrame:
    sub = pred[(pred["model"] == model) & (pred["fset"] == fset)]["conviction"]
    return sub.unstack("asset").reindex(index=index, columns=cfg.ASSETS).clip(lower=0.0)


# ---------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------

def forecast_tests(ds: pd.DataFrame, pred: pd.DataFrame, draws: int) -> pd.DataFrame:
    rows = []
    for model in pred["model"].unique():
        for a, b in PAIRS:
            r = ev.bootstrap_auc_diff(pred, ds, model, a, b, start=TEST_START, block=cfg.DAILY_BOOTSTRAP_BLOCK, draws=draws)
            r["days"] = r.pop("weeks")
            rows.append(r)
    tests = pd.DataFrame(rows).set_index(["model", "comparison"])
    tests["primary"] = tests.index.get_level_values("comparison") == f"{cfg.FULL_SET} minus {cfg.BASE_SET}"
    tests["p_holm_primary"] = np.nan
    tests.loc[tests["primary"], "p_holm_primary"] = ev.holm_adjust(tests.loc[tests["primary"], "p_value"].to_numpy())
    tests["time"] = tests.index.get_level_values("comparison") == f"{cfg.TIME_SET} minus {cfg.TIME_BASE_SET}"
    tests["p_holm_time"] = np.nan
    tests.loc[tests["time"], "p_holm_time"] = ev.holm_adjust(tests.loc[tests["time"], "p_value"].to_numpy())
    return tests


def run(models: tuple[str, ...], draws: int) -> dict:
    ds = daily.load_daily_dataset()
    years = cfg.DEV_YEARS + cfg.TEST_YEARS
    print(f"Daily walk-forward on {len(ds)} rows; models: {list(models)}; feature sets: {list(cfg.FEATURE_SETS)}")
    pred = walkforward.run(list(models), list(cfg.FEATURE_SETS), years, ds)
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_csv(cfg.PROCESSED_DIR / "predictions_daily.csv")

    out = {}
    eff = effective_sample_table(ds)
    save_table(eff, "daily_effective_sample")
    for label, (start, end) in {"dev": (DEV_START, DEV_END), "test": (TEST_START, None)}.items():
        out[label] = ev.classification_table(pred, ds, start, end)
        save_table(out[label], f"daily_forecast_quality_{label}")
    tests = forecast_tests(ds, pred, draws)
    save_table(tests, "daily_auc_difference_tests_test")
    pl.fig_auc_ablation(out["test"], "fig_daily_auc")

    with ev.annualisation(cfg.TRADING_DAYS):
        strategies = daily_strategies(ds, pred)
        headline = ev.select_headline(strategies, cfg.FULL_SET, "filter")
        model = headline.split("|")[0]
        (cfg.TABLE_DIR / "daily_headline.json").write_text(json.dumps(
            {"headline_strategy": headline, "chosen_on": f"{DEV_START[:4]}-{DEV_END[:4]} net Sharpe, {cfg.FULL_SET} filter strategies"}, indent=2))
        keys = ["buy_hold", "momentum"] + [st.strategy_key(model, f, "filter") for f in cfg.FEATURE_SETS]
        save_table(ev.performance_table(strategies, DEV_START, DEV_END, keys=keys), "daily_performance_dev", "%.2f")
        save_table(ev.performance_table(strategies, TEST_START, keys=keys), "daily_performance_test", "%.2f")
        net = lambda k: strategies[k].loc[TEST_START:, "net"]      # noqa: E731
        rows = []
        for label, a, b in (("headline minus plain momentum", headline, "momentum"),
                            ("headline minus same model on prices only", headline, st.strategy_key(model, cfg.BASE_SET, "filter")),
                            ("plain momentum minus buy and hold", "momentum", "buy_hold")):
            r = ev.bootstrap_sharpe(net(a), net(b), block=cfg.DAILY_BOOTSTRAP_BLOCK, draws=min(draws, cfg.BOOTSTRAP_DRAWS))
            r["comparison"] = label
            rows.append(r)
        save_table(pd.DataFrame(rows).set_index("comparison"), "daily_sharpe_tests_test", "%.3f")
        pl.fig_cumulative(strategies, ["buy_hold", "momentum", headline, st.strategy_key(model, cfg.BASE_SET, "filter")],
                          TEST_START, name="fig_daily_cumulative", title="Daily analysis, test years: cumulative performance")
    print(f"Headline (chosen on development years): {headline}")
    print(tests.loc[tests["primary"], ["auc_diff", "ci_low", "ci_high", "p_value", "p_holm_primary"]].round(3).to_string())
    out.update(tests=tests, effective=eff, headline=headline)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily analysis with a one-week label.")
    parser.add_argument("--quick", action="store_true", help="two models and 200 bootstrap draws (a first look)")
    args = parser.parse_args()
    models = cfg.DAILY_MODELS[:1] + cfg.DAILY_MODELS[2:3] if args.quick else cfg.DAILY_MODELS
    run(models, 200 if args.quick else cfg.AUC_BOOTSTRAP_DRAWS)


if __name__ == "__main__":
    main()
