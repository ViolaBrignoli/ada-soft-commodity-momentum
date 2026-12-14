"""
report.py
=========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Stage 4: turns the saved predictions into EVERY table and figure of the paper.
The notebooks call these functions and add the commentary, so no analysis
code is copied between files.

Outputs
  results/tables/*.csv                  (the numbers behind every table of the paper)
  results/figures/*.pdf                 (figures of the paper; small PNG copies in results/figures/preview/)

Run:  python -m ada.report.report            # everything
      python -m ada.report.report --only forecast | backtest | diagnostics

The design is pre-registered in the proposal. The primary tests (1) and (2) were fixed in
advance; test (3) was added on 11 December 2026, after the results of (1) and (2) were known and
before the complete run that uses weather in time (docs/PRESPEC.md, section 10);
everything else is reported as exploratory:

  PRIMARY    (1) Does adding crowding and weather to prices raise out-of-sample
                 AUC? (feature set PCWF minus P, each model, test years)
             (2) Is the net Sharpe ratio of the headline ML strategy higher
                 than that of plain momentum, in the test years?
             (3) Does weather read with the crop calendar and a memory (group T) add
                 to the weather anomalies alone? (feature set PWT minus PW, logit)
  HEADLINE   the model with the best net Sharpe ratio over the DEVELOPMENT
             years (2012-2018) among the PCWF "filter" strategies. The test
             years (2019-2026) play no part in this choice.
  SECONDARY  every other comparison in the tables (all exploratory).
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ada import config as cfg
from ada.evaluate import diagnostics as dg
from ada.evaluate import evaluation as ev
from ada.prep import features
from ada.report import plotting as pl
from ada.evaluate import strategies as st

DEV_START, DEV_END = f"{cfg.DEV_YEARS[0]}-01-01", f"{cfg.DEV_YEARS[-1]}-12-31"
TEST_START = cfg.TEST_START


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def save_table(df: pd.DataFrame, name: str, float_format: str = "%.3f") -> None:
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.TABLE_DIR / f"{name}.csv")


def load_predictions() -> pd.DataFrame:
    return pd.read_csv(cfg.PROCESSED_DIR / "predictions.csv", parse_dates=["date"]).set_index(["date", "asset"])


def _years(strategy: pd.DataFrame, start: str) -> pd.Series:
    net = strategy.loc[start:, "net"]
    return net.groupby(net.index.year).apply(ev.sharpe)


# ---------------------------------------------------------------------------
# Forecast quality
# ---------------------------------------------------------------------------

def forecast_report(ds: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """AUC, Brier and log loss by model and feature set, plus bootstrap tests of what each source adds."""
    out = {}
    for label, (start, end) in {"dev": (DEV_START, DEV_END), "test": (TEST_START, None)}.items():
        clf = ev.classification_table(pred, ds, start, end)
        save_table(clf, f"forecast_quality_{label}")
        out[label] = clf

    pairs = [("PC", "P"), ("PW", "P"), ("PF", "P"), ("PCWF", "P"), ("PCWF", "PC"), ("PCWF", "PW"), ("PCWF", "PF"),
             (cfg.TIME_SET, cfg.TIME_BASE_SET), ("PCWFT", "PCWF"), ("PCWFT", "P")]
    rows = []
    for model in pred["model"].unique():
        for a, b in pairs:
            rows.append(ev.bootstrap_auc_diff(pred, ds, model, a, b, start=TEST_START))
    tests = pd.DataFrame(rows).set_index(["model", "comparison"])
    tests["primary"] = tests.index.get_level_values("comparison") == "PCWF minus P"
    # H1 is tested once per model (six tests): Holm-adjusted p-values for that family. H3, the weather-in-time contrast
    # (PWT minus PW), is a second family of the same size with its own Holm adjustment.
    tests["p_holm_primary"] = np.nan
    tests.loc[tests["primary"], "p_holm_primary"] = ev.holm_adjust(tests.loc[tests["primary"], "p_value"].to_numpy())
    tests["time"] = tests.index.get_level_values("comparison") == f"{cfg.TIME_SET} minus {cfg.TIME_BASE_SET}"
    tests["p_holm_time"] = np.nan
    tests.loc[tests["time"], "p_holm_time"] = ev.holm_adjust(tests.loc[tests["time"], "p_value"].to_numpy())
    save_table(tests, "auc_difference_tests_test")
    out["auc_tests"] = tests

    pl.fig_auc_ablation(out["test"])
    out["by_group"] = group_forecast_quality(ds, pred)
    return out


def group_forecast_quality(ds: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Test-year AUC by group of commodities: the three softs of the proposal against the four added assets."""
    df = ev.labelled_predictions(pred, ds, TEST_START)
    df["group"] = df.index.get_level_values("asset").map(cfg.GROUP_OF)
    rows = [{"model": m, "fset": f, "group": g, "n": len(d), "auc": roc_auc_score(d["y"], d["score"])}
            for (m, f, g), d in df.groupby(["model", "fset", "group"], sort=False) if d["y"].nunique() == 2]
    table = pd.DataFrame(rows).set_index(["model", "fset", "group"])
    save_table(table, "forecast_by_group_test")
    return table


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

def backtest_report(ds: pd.DataFrame, pred: pd.DataFrame) -> dict:
    out = {}
    strategies = st.all_strategies(ds, pred)
    out["strategies"] = strategies

    headline = ev.select_headline(strategies, "PCWF", "filter")
    model = headline.split("|")[0]
    ablation = {f: st.strategy_key(model, f, "filter") for f in cfg.FEATURE_SETS}
    out["headline"] = headline
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.TABLE_DIR / "headline.json").write_text(json.dumps(
        {"headline_strategy": headline, "chosen_on": f"{DEV_START[:4]}-{DEV_END[:4]} net Sharpe, PCWF filter strategies"},
        indent=2))
    print(f"Headline strategy (chosen on development years only): {headline}")

    # --- tables ---
    benchmarks = ["buy_hold", "momentum", "crowding_rule"]
    main_keys = benchmarks + list(ablation.values()) + [st.strategy_key(model, "PCWF", "signed")]
    out["dev"] = ev.performance_table(strategies, DEV_START, DEV_END, keys=main_keys)
    out["test"] = ev.performance_table(strategies, TEST_START, keys=main_keys)
    out["test_all"] = ev.performance_table(strategies, TEST_START)
    save_table(out["dev"], "performance_dev", "%.2f")
    save_table(out["test"], "performance_test", "%.2f")
    save_table(out["test_all"], "performance_test_all_models", "%.2f")

    # --- Sharpe tests on the test years ---
    net = lambda k: strategies[k].loc[TEST_START:, "net"]      # noqa: E731
    comparisons = [
        ("PRIMARY: headline PCWF minus plain momentum", headline, "momentum"),
        ("headline PCWF minus crowding rule", headline, "crowding_rule"),
        ("headline PCWF minus headline model on prices only", headline, ablation["P"]),
        ("headline PCWF minus headline model with positioning only", headline, ablation["PC"]),
        ("headline PCWF minus headline model with weather only", headline, ablation["PW"]),
        ("headline PCWF minus headline model with currencies only", headline, ablation["PF"]),
        ("headline model with weather in time (PCWFT) minus headline PCWF", ablation["PCWFT"], headline),
        ("headline model with weather and weather in time (PWT) minus weather only (PW)", ablation["PWT"], ablation["PW"]),
        ("plain momentum minus buy and hold", "momentum", "buy_hold"),
    ]
    rows = []
    for label, a, b in comparisons:
        r = ev.bootstrap_sharpe(net(a), net(b))
        r["comparison"] = label
        rows.append(r)
    levels = ev.bootstrap_sharpe(net(headline))
    levels["comparison"] = "headline PCWF: Sharpe level (null: zero)"
    rows.append(levels)
    out["sharpe_tests"] = pd.DataFrame(rows).set_index("comparison")
    save_table(out["sharpe_tests"], "sharpe_tests_test", "%.3f")

    # --- cost sensitivity (test years) ---
    keys = benchmarks + [headline, ablation["P"]]
    costs = {}
    for bps in cfg.COST_SENSITIVITY_BPS:
        s2 = st.all_strategies(ds, pred[pred["model"] == model], cost_bps=bps)
        costs[bps] = {k: ev.sharpe(s2[k].loc[TEST_START:, "net"]) for k in keys}
    out["costs"] = pd.DataFrame(costs)
    out["costs"].index.name = "strategy"
    save_table(out["costs"], "cost_sensitivity", "%.2f")

    # --- year by year ---
    year_keys = ["buy_hold", "momentum", "crowding_rule", headline]
    out["by_year"] = pd.DataFrame({k: _years(strategies[k], TEST_START) for k in year_keys})
    save_table(out["by_year"], "sharpe_by_year", "%.2f")

    # --- per-model summary: the whole model zoo on the test years ---
    summary = []
    clf = ev.classification_table(pred, ds, TEST_START)
    for m in pred["model"].unique():
        row = {"model": m}
        for f in ("P", "PCWF"):
            row[f"AUC {f}"] = clf.loc[(m, f), "auc"] if (m, f) in clf.index else np.nan
            key = st.strategy_key(m, f, "filter")
            row[f"net Sharpe {f}"] = ev.sharpe(strategies[key].loc[TEST_START:, "net"]) if key in strategies else np.nan
        summary.append(row)
    out["model_summary"] = pd.DataFrame(summary).set_index("model")
    save_table(out["model_summary"], "model_summary_test", "%.3f")

    # --- figures ---
    pl.fig_cumulative(strategies, benchmarks + [headline, ablation["P"]], TEST_START)
    pl.fig_cumulative(strategies, benchmarks + [headline, ablation["P"]], DEV_START, DEV_END,
                      name="fig_cumulative_dev", title="Development years: cumulative performance")
    pl.fig_cost_sensitivity(out["costs"])
    pl.fig_year_by_year(out["by_year"])
    return out


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def diagnostics_report(ds: pd.DataFrame) -> dict:
    out = {}
    pca = dg.crowding_pca(ds)
    out["pca"] = pca
    save_table(pd.concat([pca["explained"].rename("variance_share"), pca["loadings"]["PC1"].rename("PC1_loading_by_asset")],
                         axis=1), "pca_summary")
    buckets = dg.payoff_by_pc1_bucket(ds, pca["pc1"])
    save_table(buckets, "crowding_buckets")
    out["buckets"] = buckets

    regimes, bic = dg.fit_regimes(ds)
    out["regimes"], out["bic"] = regimes, bic
    out["regime_test"] = dg.regime_table(ds, regimes, start=TEST_START)
    out["regime_dev"] = dg.regime_table(ds, regimes, start=DEV_START, end=DEV_END)
    save_table(bic, "regime_bic", "%.0f")
    save_table(out["regime_test"], "regimes_test", "%.2f")
    save_table(out["regime_dev"], "regimes_dev", "%.2f")

    out["two_way_dev"] = dg.two_way_table(ds, DEV_START, DEV_END)
    out["two_way_test"] = dg.two_way_table(ds, TEST_START)
    save_table(out["two_way_dev"], "two_way_dev", "%.2f")
    save_table(out["two_way_test"], "two_way_test", "%.2f")

    out["coefficients"] = dg.logit_coefficients(ds).to_frame()
    save_table(out["coefficients"], "logit_coefficients")

    pl.fig_pca(pca)
    pl.fig_crowding_buckets(buckets, ds["y"].mean())
    pl.fig_regimes(out["regime_test"], name="fig_regimes")
    pl.fig_two_way(out["two_way_test"])
    return out


def crop_calendar_table() -> pd.DataFrame:
    """The critical months of every feature region (config.CROP_CALENDAR), one row per region, with the basis of each."""
    month = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rows = [{"region": r, "commodity": cfg.WEATHER_REGIONS_ALL[r][0],
             "growth_months": " ".join(month[m - 1] for m in sorted(c["growth"])),
             "frost_months": " ".join(month[m - 1] for m in sorted(c["frost"])) or "none",
             "basis": c["basis"]}
            for r, c in cfg.CROP_CALENDAR.items() if r in cfg.FEATURE_REGIONS]
    return pd.DataFrame(rows).set_index("region")


def frost_by_region_table() -> pd.DataFrame:
    """
    Does the frost threshold (minimum temperature at or below config.FROST_C) ever trigger in the data? One row per feature
    region: frost days over the whole history, weeks with a frost day, the coldest night, and the coldest night of July 2021
    (the month of the best-known Brazilian coffee frost). Read from the weekly weather and the raw daily weather of the
    variant's source. A region whose count is zero has a constant frost feature: the 25 km reanalysis grid smooths the cold
    air that pools in valleys, so it cannot see the local frosts the crop calendar is about.
    """
    weather = pd.read_csv(cfg.PROCESSED_DIR / "weekly_weather.csv", parse_dates=["date"])
    name = "weather_daily_nasa.csv" if cfg.WEATHER_SOURCE == "nasa" else "weather_daily.csv"
    daily = pd.read_csv(cfg.RAW_DIR / name, usecols=["date", "region", "temperature_2m_min"], parse_dates=["date"])
    july = daily[(daily["date"] >= "2021-07-01") & (daily["date"] <= "2021-07-31")]
    rows = []
    for r in cfg.FEATURE_REGIONS:
        w, d = weather[weather["region"] == r], daily[daily["region"] == r]
        rows.append({"region": r, "commodity": cfg.WEATHER_REGIONS_ALL[r][0],
                     "frost_days": int(w["frost_days"].sum()), "weeks_with_frost": int((w["frost_days"] > 0).sum()),
                     "weeks": int(len(w)), "coldest_night_C": float(d["temperature_2m_min"].min()),
                     "coldest_night_jul2021_C": float(july[july["region"] == r]["temperature_2m_min"].min())})
    return pd.DataFrame(rows).set_index("region")


def data_report() -> None:
    """Overview figure and the dataset description table."""
    panel = pd.read_csv(cfg.PROCESSED_DIR / "weekly_panel.csv", parse_dates=["date"])
    weather = pd.read_csv(cfg.PROCESSED_DIR / "weekly_weather.csv", parse_dates=["date"])
    pl.fig_data_overview(panel, weather)
    pl.fig_new_signals(pd.read_csv(cfg.PROCESSED_DIR / "weekly_enso.csv", index_col=0, parse_dates=True),
                       pd.read_csv(cfg.PROCESSED_DIR / "weekly_fx.csv", index_col=0, parse_dates=True), weather)
    if {"minas_gerais_coffee", "florida_orange_juice"} <= set(weather["region"]):
        pl.fig_weather_in_time(weather)
    save_table(crop_calendar_table(), "crop_calendar")
    save_table(frost_by_region_table(), "frost_by_region", "%.1f")
    ds = features.load_dataset()
    d = ds.reset_index()
    desc = pd.DataFrame({
        "first_week": d.groupby("asset")["date"].min().dt.date,
        "last_week": d.groupby("asset")["date"].max().dt.date,
        "rows": d.groupby("asset").size(),
        "labelled_rows": d.groupby("asset")["y"].count(),
        "share_long_trades_%": 100 * d.groupby("asset")["side"].apply(lambda s: (s > 0).mean()),
        "share_profitable_%": 100 * d.groupby("asset")["y"].mean(),
    })
    save_table(desc, "dataset_description", "%.1f")


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["data", "forecast", "backtest", "diagnostics"])
    args = parser.parse_args()
    ds = features.load_dataset()
    if args.only in (None, "data"):
        data_report()
    if args.only in (None, "forecast", "backtest"):
        pred = load_predictions()
    if args.only in (None, "forecast"):
        forecast_report(ds, pred)
    if args.only in (None, "backtest"):
        backtest_report(ds, pred)
    if args.only in (None, "diagnostics"):
        diagnostics_report(ds)
    print(f"Tables in {cfg.TABLE_DIR}, figures in {cfg.FIG_DIR}")


if __name__ == "__main__":
    main()
