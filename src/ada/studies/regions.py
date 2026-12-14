"""
regions.py
==========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Stage 5 study (exploratory, pre-specified in docs/PRESPEC.md): WHERE does the weather that matters fall?

The main analysis pools all growing regions of a commodity into one weather signal. This stage opens the signal up
and asks, region by region, whether a weather shock there goes together with the 52-week momentum trade of its
commodity paying off less (or more) often. It answers questions such as: does Ivory Coast matter more for cocoa
than Ghana, Brazil more than Vietnam for coffee, the US Midwest more than Mato Grosso for soybeans?

DESIGN (fixed before any result was looked at)
  * Unit of analysis: one region and one weather variable (rain, temperature, and the water balance = rain minus
    evapotranspiration, which only ERA5 has). Regions: the 20 of config.py (13 core regions feeding the features of
    the seven-asset universe, 7 extra regions used only here).
  * Shock: the 13-week anomaly of the variable is at least SEVERE_Z = 1 standard deviation away from the
    same calendar window in earlier years, in either direction (|z| >= 1). The anomaly uses earlier years only.
  * Outcome: did the 52-week momentum trade of the commodity make money over the next 4 weeks (the label y).
  * Statistic: hit rate in shock weeks minus hit rate in all other weeks (the "gap"), with a 95% circular
    block-bootstrap interval (13-week blocks, like the rest of the project) and a two-sided bootstrap p-value.
  * Multiple testing: Holm adjustment over the whole family of region x variable tests (60 with ERA5, 40 with NASA), separately for each
    period. Nothing is selected, so no period is "used up": all years is the headline, and development
    (2012-2018) versus test (2019-2026) is a consistency check of the same tests.
  * No direction is imposed: a shock might make a trend persist (a supply shock that is priced in slowly) or
    fail (a shock that is priced in at once). Both are reported.

STATUS. Exploratory, like the other studies, but with an honest multiple-testing correction. A region that survives Holm
in all years AND has the same sign in both subperiods is the strongest evidence this project can give for a
regional weather effect; anything else is described, not claimed.

Run:    PYTHONPATH=src python -m ada.studies.regions            (through `python run.py` normally)
        PYTHONPATH=src python -m ada.studies.regions --compare  (ERA5 against NASA POWER, needs both runs; see README)
Needs:  data/processed/dataset.csv and weekly_weather.csv (stage 2)
Writes: results/tables/regions_attribution.*, regions_replication.csv, results/figures/fig_regions.*
"""

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from ada import config as cfg
from ada.evaluate import evaluation as ev
from ada.prep import features
from ada.report import plotting as pl
from ada.report.report import save_table

SEVERE_Z = 1.0                       # a shock is |z| >= 1 against the same window of earlier years
MIN_N = 50                           # a test needs this many shock weeks and this many other weeks
VARIABLES = {"precip_z_13": "rain", "temp_z_13": "temperature", "water_z_13": "water balance"}
PERIODS = {"all years": None, "development": cfg.DEV_YEARS, "test": cfg.TEST_YEARS}


# ---------------------------------------------------------------------------
# Anomalies of every region
# ---------------------------------------------------------------------------

def regional_anomalies(weather: pd.DataFrame) -> pd.DataFrame:
    """13-week rain, water-balance and temperature anomalies of every region (earlier years only; no look-ahead)."""
    windows = features.region_window_anomalies(weather)
    rain = windows[["date", "region"] + [c for c in ("precip_z_13", "water_z_13") if c in windows]]
    weekly = features.region_anomalies(weather)
    parts = []
    for region, d in weekly.groupby("region"):
        t = d.set_index("date")["temp_z"].asfreq("W-FRI")
        parts.append(pd.DataFrame({"date": t.index, "region": region,
                                   "temp_z_13": t.rolling(13, min_periods=13).mean().to_numpy()}))
    out = rain.merge(pd.concat(parts, ignore_index=True), on=["date", "region"], how="outer")
    out["commodity"] = out["region"].map({r: v[0] for r, v in cfg.WEATHER_REGIONS_ALL.items()})
    return out


# ---------------------------------------------------------------------------
# One test: hit-rate gap between shock weeks and the others
# ---------------------------------------------------------------------------

def _gap_test(y: np.ndarray, severe: np.ndarray, draws: int, rng: np.random.Generator) -> dict:
    """Gap = hit rate in shock weeks minus hit rate in other weeks, with a block-bootstrap interval and p-value."""
    n = len(y)
    s = severe.astype(float)
    n_s, n_o = int(s.sum()), int(n - s.sum())
    base = {"n_shock": n_s, "n_other": n_o}
    if n_s < MIN_N or n_o < MIN_N:
        return {**base, "hit_shock": np.nan, "hit_other": np.nan, "gap": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan}
    hit_s, hit_o = y[severe].mean(), y[~severe].mean()
    idx = np.array([ev.circular_block_indices(n, cfg.BOOTSTRAP_BLOCK, rng) for _ in range(draws)])
    yb, sb = y[idx], s[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (yb * sb).sum(1) / sb.sum(1) - (yb * (1 - sb)).sum(1) / (1 - sb).sum(1)
    boot = boot[~np.isnan(boot)]
    gap = hit_s - hit_o
    return {**base, "hit_shock": hit_s, "hit_other": hit_o, "gap": gap,
            "ci_low": float(np.quantile(boot, 0.025)), "ci_high": float(np.quantile(boot, 0.975)),
            "p_value": ev._bootstrap_p(boot, gap)}


def attribution_table(ds: pd.DataFrame, anomalies: pd.DataFrame, draws: int = cfg.AUC_BOOTSTRAP_DRAWS,
                      seed: int = cfg.SEED, severe_z: float = SEVERE_Z) -> pd.DataFrame:
    """
    The gap of every region x variable in every period, with Holm-adjusted p-values within each period.

    `ds` is indexed by (date, asset) and holds the label y; `anomalies` has date, region, commodity and the 13-week
    anomalies precip_z_13, temp_z_13 and (ERA5 only) water_z_13 (see regional_anomalies).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for region in sorted(anomalies["region"].unique()):
        a = anomalies[anomalies["region"] == region].set_index("date")
        commodity = a["commodity"].iloc[0]
        if commodity not in ds.index.get_level_values("asset"):
            continue
        y_all = ds["y"].xs(commodity, level="asset").dropna()
        for var, var_name in VARIABLES.items():
            if var not in a or a[var].notna().sum() == 0:           # e.g. the water balance has no NASA version
                continue
            both = pd.concat([y_all.rename("y"), a[var].rename("z")], axis=1, join="inner").dropna()
            for period, years in PERIODS.items():
                d = both if years is None else both[both.index.year.isin(years)]
                res = _gap_test(d["y"].to_numpy(), (d["z"].abs() >= severe_z).to_numpy(), draws, rng) \
                    if len(d) else _gap_test(np.array([]), np.array([], dtype=bool), draws, rng)
                rows.append({"region": region, "commodity": commodity, "variable": var_name,
                             "period": period, **res})
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    for period in PERIODS:
        m = table["period"] == period
        table.loc[m, "p_holm"] = ev.holm_adjust(table.loc[m, "p_value"].to_numpy())
    return table


def replication_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Do the development-years gaps predict the test-years gaps? (every region x variable test, not a selected subset)"""
    w = (table.pivot_table(index=["region", "variable"], columns="period", values="gap").dropna(subset=["development", "test"]))
    rho = stats.spearmanr(w["development"], w["test"])
    allp = table[table["period"] == "all years"]
    return pd.DataFrame([{
        "region_variable_pairs": len(w),
        "share_same_sign_dev_test": float((np.sign(w["development"]) == np.sign(w["test"])).mean()),
        "spearman_dev_test": float(rho.statistic), "spearman_p": float(rho.pvalue),
        "tests_all_years": int(allp["p_value"].notna().sum()),
        "significant_unadjusted_5pct": int((allp["p_value"] < 0.05).sum()),
        "significant_after_holm_5pct": int((allp["p_holm"] < 0.05).sum()),
        "expected_false_positives_unadjusted": float(0.05 * allp["p_value"].notna().sum()),
    }])


# ---------------------------------------------------------------------------
# Comparison of the two weather sources
# ---------------------------------------------------------------------------

def compare_sources() -> pd.DataFrame:
    """
    ERA5 against NASA POWER: do the two reanalyses give the same regional picture?

    Reads the attribution tables of the two runs and correlates the all-years gaps region by region.
    """
    era5 = pd.read_csv(cfg.results_dir("main") / "tables" / "regions_attribution.csv")
    nasa = pd.read_csv(cfg.results_dir("nasa") / "tables" / "regions_attribution.csv")
    key = ["region", "variable"]
    a = era5[era5["period"] == "all years"].set_index(key)[["gap", "p_holm"]]
    b = nasa[nasa["period"] == "all years"].set_index(key)[["gap", "p_holm"]]
    j = a.join(b, lsuffix="_era5", rsuffix="_nasa").dropna(subset=["gap_era5", "gap_nasa"])
    rho = stats.spearmanr(j["gap_era5"], j["gap_nasa"])
    out = pd.DataFrame([{
        "region_variable_pairs": len(j),
        "spearman_gap_era5_nasa": float(rho.statistic), "spearman_p": float(rho.pvalue),
        "share_same_sign": float((np.sign(j["gap_era5"]) == np.sign(j["gap_nasa"])).mean()),
        "holm_significant_era5": int((j["p_holm_era5"] < 0.05).sum()),
        "holm_significant_nasa": int((j["p_holm_nasa"] < 0.05).sum()),
    }])
    path = cfg.results_dir("nasa") / "tables"
    out.to_csv(path / "regions_source_agreement.csv", index=False)
    j.reset_index().to_csv(path / "regions_source_agreement_detail.csv", index=False)
    print(out.round(3).to_string(index=False))
    return out


def compare_h1_sources() -> pd.DataFrame | None:
    """
    ERA5 against NASA POWER for the main question: the PCWF minus P AUC gain of every model side by side. Needs the
    main run (results/) and the run with ADA_WEATHER_SOURCE=nasa (results/robustness/nasa/). The NASA feature set has no water
    balance (NASA POWER has no evapotranspiration), so its PCWF is slightly smaller than the ERA5 one.
    """
    p_era5 = cfg.results_dir("main") / "tables" / "auc_difference_tests_test.csv"
    p_nasa = cfg.results_dir("nasa") / "tables" / "auc_difference_tests_test.csv"
    if not (p_era5.exists() and p_nasa.exists()):
        print("  (H1 source comparison skipped: needs results/ and results/robustness/nasa/)")
        return None
    cols = ["model", "comparison", "auc_diff", "ci_low", "ci_high"]
    a = pd.read_csv(p_era5)[cols].set_index(["model", "comparison"])
    b = pd.read_csv(p_nasa)[cols].set_index(["model", "comparison"])
    j = a.join(b, lsuffix="_era5", rsuffix="_nasa")
    j = j.loc[j.index.get_level_values("comparison") == "PCWF minus P"]
    path = cfg.results_dir("nasa") / "tables"
    path.mkdir(parents=True, exist_ok=True)
    j.to_csv(path / "weather_source_h1.csv")
    print(j.round(3).to_string())
    return j


# ---------------------------------------------------------------------------

def run(quick: bool = False) -> dict:
    """The regional attribution of the primary run (weekly dataset, every region of the weather file)."""
    ds = features.load_dataset()
    weather = pd.read_csv(cfg.PROCESSED_DIR / "weekly_weather.csv", parse_dates=["date"])
    weather = weather[weather["region"].isin(cfg.WEATHER_REGIONS_ALL)]
    print(f"Regions in the weather file: {weather['region'].nunique()} "
          f"({len([r for r in cfg.FEATURE_REGIONS if r in set(weather['region'])])} core)")
    anomalies = regional_anomalies(weather)
    table = attribution_table(ds, anomalies, draws=200 if quick else cfg.AUC_BOOTSTRAP_DRAWS)
    summary = replication_summary(table)
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    save_table(table.set_index(["period", "region", "variable"]), "regions_attribution")
    summary.to_csv(cfg.TABLE_DIR / "regions_replication.csv", index=False)
    pl.fig_regions(table)
    print(summary.round(3).to_string(index=False))
    top = table[(table["period"] == "all years")].sort_values("p_value").head(8)
    print("\nSmallest p-values, all years:")
    print(top[["region", "variable", "n_shock", "hit_shock", "hit_other", "gap", "p_value", "p_holm"]].round(3).to_string(index=False))
    return {"table": table, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Regional weather attribution.")
    parser.add_argument("--compare", action="store_true", help="Compare the ERA5 and NASA POWER runs.")
    parser.add_argument("--quick", action="store_true", help="200 bootstrap draws (a first look).")
    args = parser.parse_args()
    if args.compare:
        try:
            compare_sources()
        except FileNotFoundError as exc:
            print(f"  (regional source comparison skipped: {exc.filename} is missing; run the main and the NASA run first)")
        compare_h1_sources()
        return
    run(args.quick)


if __name__ == "__main__":
    main()
