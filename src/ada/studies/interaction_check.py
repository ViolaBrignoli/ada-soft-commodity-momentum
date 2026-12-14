"""
interaction_check.py
====================

Stage 5 (exploratory): does the crowding x weather pattern replicate out of sample?

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

WHY. The descriptive grid of the project (diagnostics.two_way_table) shows that the
share of momentum trades that profit depends on speculative crowding AND on the
size of the weather shock together. In the development years (2012-2018) one cell
stood out: when speculators are NOT crowded with the trend and the weather shock
is severe, momentum trades profit far less often than average. This script asks
the honest follow-up question: was that a fluke of the development years?

HOW. Nothing is tuned on the test years.
  1. The cell to avoid is chosen by a fixed rule on the DEVELOPMENT years only: the
     cell with the lowest hit rate among cells with at least MIN_CELL_N trades.
  2. A selection-honest check on the development years: how often would the
     worst of nine cells look at least this bad by pure chance? (The outcome
     series is shifted in time against the cell labels, which keeps the
     autocorrelation of both and destroys any link between them.)
  3. The rule is then applied once to the TEST years (2019-2026):
       * hit rate inside the chosen cell versus all other trades, with a 95%
         circular block-bootstrap interval (13-week blocks, like the rest of
         the project) and a one-sided p-value for the direction fixed on the
         development years;
       * replication table for all nine cells, development versus test;
       * net Sharpe ratio of "plain momentum that skips the chosen cell"
         against plain momentum, with a block-bootstrap interval;
       * the same by asset.

STATUS. Exploratory. The test years were already looked at in the main
analysis, so this is NOT one of the two pre-registered tests, and nine cells
were examined. It is reported next to them, never in place of them.

Run:   python -m ada.studies.interaction_check
Needs: data/processed/dataset.csv (stage 2)
Writes: results/tables/interaction_cells.*, interaction_test.*, interaction_by_asset.csv,
        results/figures/fig_interaction.*
"""

import numpy as np
import pandas as pd

from ada import config as cfg
from ada.evaluate import diagnostics as dg
from ada.evaluate import evaluation as ev
from ada.prep import features
from ada.report import plotting as pl
from ada.evaluate import strategies as st
from ada.report.report import save_table

CROWD_LABELS = ["low", "medium", "high"]
WEATHER_LABELS = ["calm", "moderate", "severe"]
MIN_CELL_N = 100            # a cell needs this many development trades to be chosen
SHIFT_DRAWS = 2000          # time shifts used for the selection-honest check
DRAWS = cfg.AUC_BOOTSTRAP_DRAWS
DEV_START, DEV_END = f"{cfg.DEV_YEARS[0]}-01-01", f"{cfg.DEV_YEARS[-1]}-12-31"


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

def cell_labels(ds: pd.DataFrame) -> pd.DataFrame:
    """
    Crowding (low / medium / high, in the direction of the trade) and weather shock
    (calm / moderate / severe) of every row. The tercile cut-offs use rows up to the
    end of the development years and are then fixed, exactly as in
    diagnostics.two_way_table, so both give the same grid.
    """
    shock = dg.regime_inputs(ds)["weather_shock"]
    crowd = ds["dir_crowd_z"]
    dev = ds.index.get_level_values("date") <= pd.Timestamp(DEV_END)
    cuts_c = np.nanquantile(crowd[dev], [1 / 3, 2 / 3])
    cuts_s = np.nanquantile(shock[dev], [1 / 3, 2 / 3])
    return pd.DataFrame({
        "crowding": np.array(CROWD_LABELS)[np.searchsorted(cuts_c, crowd)],
        "weather": np.array(WEATHER_LABELS)[np.searchsorted(cuts_s, shock)],
    }, index=ds.index)


def cell_name(crowding, weather) -> str:
    return f"{crowding} crowding, {weather} weather"


def all_cells() -> list[tuple[str, str]]:
    return [(c, w) for c in CROWD_LABELS for w in WEATHER_LABELS]


def choose_cell(ds: pd.DataFrame, cells: pd.DataFrame) -> tuple[str, str]:
    """The development-years cell with the lowest hit rate among cells with >= MIN_CELL_N trades."""
    d = ds[["y"]].join(cells).dropna(subset=["y"])
    d = d[_window_mask(d, DEV_START, DEV_END)]
    g = d.groupby(["crowding", "weather"]).agg(n=("y", "size"), hit=("y", "mean"))
    g = g[g["n"] >= MIN_CELL_N]
    return tuple(g["hit"].idxmin())


# ---------------------------------------------------------------------------
# Block bootstrap over weeks (the assets of one week stay together)
# ---------------------------------------------------------------------------

def weekly_counts(d: pd.DataFrame, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per calendar week of `d`: number of profitable trades and number of trades where `mask` holds."""
    dates = d.index.get_level_values("date")
    weeks = pd.Index(sorted(dates.unique()))
    pos = weeks.get_indexer(dates)
    succ = np.bincount(pos, weights=(d["y"].to_numpy() * mask), minlength=len(weeks))
    cnt = np.bincount(pos, weights=mask.astype(float), minlength=len(weeks))
    return succ, cnt


def _boot_indices(n_weeks: int, draws: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([ev.circular_block_indices(n_weeks, cfg.BOOTSTRAP_BLOCK, rng) for _ in range(draws)])


def _rate(succ, cnt, idx):
    c = cnt[idx].sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, succ[idx].sum(axis=-1) / c, np.nan)


def hit_rate_ci(d: pd.DataFrame, mask: np.ndarray, draws: int = DRAWS, seed: int = cfg.SEED) -> dict:
    """Hit rate of the trades where `mask` holds, with a 95% block-bootstrap interval."""
    succ, cnt = weekly_counts(d, mask)
    idx = _boot_indices(len(succ), draws, seed)
    boot = _rate(succ, cnt, idx)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    n = int(cnt.sum())
    return {"n": n, "hit_rate": float(succ.sum() / cnt.sum()) if n else np.nan, "ci_low": lo, "ci_high": hi}


def hit_rate_gap(d: pd.DataFrame, in_cell: np.ndarray, draws: int = DRAWS, seed: int = cfg.SEED) -> dict:
    """Hit rate inside the cell minus hit rate outside it, with a 95% interval and a one-sided p (H1: gap < 0)."""
    s1, c1 = weekly_counts(d, in_cell)
    s0, c0 = weekly_counts(d, ~in_cell)
    idx = _boot_indices(len(s1), draws, seed)
    boot = _rate(s1, c1, idx) - _rate(s0, c0, idx)
    boot = boot[~np.isnan(boot)]
    observed = s1.sum() / c1.sum() - s0.sum() / c0.sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_one = (1 + (boot - boot.mean() <= observed).sum()) / (len(boot) + 1)
    return {"estimate": float(observed), "ci_low": lo, "ci_high": hi, "p_value": float(p_one)}


# ---------------------------------------------------------------------------
# Selection-honest check on the development years
# ---------------------------------------------------------------------------

def worst_cell_by_chance(d: pd.DataFrame, draws: int = SHIFT_DRAWS,
                         seed: int = cfg.SEED) -> dict:
    """
    `d` holds the labelled development rows with their `crowding` and `weather` cell.
    How often does the WORST of the nine cells look at least as bad as observed when the outcomes are
    shifted in time against the cell labels? A small share means the dip is unlikely to be only the
    result of picking the lowest of nine numbers.
    """
    codes = (d["crowding"].map({c: i for i, c in enumerate(CROWD_LABELS)}) * 3
             + d["weather"].map({w: i for i, w in enumerate(WEATHER_LABELS)}))
    wide_code = codes.unstack("asset").reindex(columns=cfg.ASSETS).to_numpy()
    wide_y = d["y"].unstack("asset").reindex(columns=cfg.ASSETS).to_numpy()
    n_weeks = wide_code.shape[0]
    ok = ~np.isnan(wide_code)
    code_int = np.where(ok, wide_code, 0).astype(int)

    def worst(y):
        valid = ok & ~np.isnan(y)
        n = np.bincount(code_int[valid], minlength=9)
        s = np.bincount(code_int[valid], weights=y[valid], minlength=9)
        big = n >= MIN_CELL_N
        return (s[big] / n[big]).min() if big.any() else np.nan

    observed = worst(wide_y)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(cfg.BOOTSTRAP_BLOCK, max(cfg.BOOTSTRAP_BLOCK + 1, n_weeks - cfg.BOOTSTRAP_BLOCK), size=draws)
    sim = np.array([worst(np.roll(wide_y, k, axis=0)) for k in shifts])
    sim = sim[~np.isnan(sim)]
    return {"observed_worst_cell_hit_rate": float(observed),
            "chance_mean_worst_cell_hit_rate": float(sim.mean()),
            "p_value": float((1 + (sim <= observed).sum()) / (len(sim) + 1))}


# ---------------------------------------------------------------------------
# Strategy: plain momentum that skips the chosen cell
# ---------------------------------------------------------------------------

def skip_cell_backtest(ds: pd.DataFrame, avoid: pd.Series, cost_bps: float = cfg.COST_BPS) -> pd.DataFrame:
    """Plain momentum (same weights, tranches and costs as the project) with the avoided trades set to zero."""
    side, vol, ret_next = st.wide(ds, "side"), st.wide(ds, "vol_26"), st.wide(ds, "ret_next")
    skip = st.wide(ds.assign(skip=avoid.astype(float)), "skip").reindex_like(side).fillna(0.0)
    conviction = 1.0 - skip
    return st.run_backtest(st.tranche_average(st.vol_scaled_weights(side, vol, conviction)), ret_next, cost_bps)


def momentum_backtest(ds: pd.DataFrame, cost_bps: float = cfg.COST_BPS) -> pd.DataFrame:
    return skip_cell_backtest(ds, pd.Series(False, index=ds.index), cost_bps)


# ---------------------------------------------------------------------------
# The whole check
# ---------------------------------------------------------------------------

def interaction_check(ds: pd.DataFrame) -> dict:
    cells = cell_labels(ds)
    chosen = choose_cell(ds, cells)
    in_cell = ((cells["crowding"] == chosen[0]) & (cells["weather"] == chosen[1]))
    label = cell_name(*chosen)

    lab = ds[["y"]].join(cells).dropna(subset=["y"])
    periods = {"development": (DEV_START, DEV_END), "test": (cfg.TEST_START, None)}
    sub = {k: lab[_window_mask(lab, a, b)] for k, (a, b) in periods.items()}

    # --- all nine cells, both periods ---
    rows = []
    for period, d in sub.items():
        for crowding, weather in all_cells():
            m = ((d["crowding"] == crowding) & (d["weather"] == weather)).to_numpy()
            rows.append({"period": period, "crowding": crowding, "weather": weather,
                         **hit_rate_ci(d, m)})
    cells_table = pd.DataFrame(rows)

    # --- selection-honest check (development years) ---
    chance = worst_cell_by_chance(sub["development"])

    # --- hit rate gap in the test years ---
    d_test, d_dev = sub["test"], sub["development"]
    m_test = in_lab_mask(d_test, in_cell)
    m_dev = in_lab_mask(d_dev, in_cell)
    gap_test = hit_rate_gap(d_test, m_test)
    gap_dev = hit_rate_gap(d_dev, m_dev)
    inside_test = hit_rate_ci(d_test, m_test)
    outside_test = hit_rate_ci(d_test, ~m_test)

    # --- strategy: momentum that skips the cell ---
    base = momentum_backtest(ds)
    filt = skip_cell_backtest(ds, in_cell)
    strat_rows = []
    for period, (a, b) in periods.items():
        bt_f, bt_b = ev.in_window(filt, a, b), ev.in_window(base, a, b)
        diff = ev.bootstrap_sharpe(bt_f["net"], bt_b["net"])
        strat_rows.append({
            "period": period,
            "sharpe_momentum": ev.sharpe(bt_b["net"]), "sharpe_skip_cell": ev.sharpe(bt_f["net"]),
            "difference": diff["estimate"], "ci_low": diff["ci_low"], "ci_high": diff["ci_high"],
            "p_value": diff["p_value"],
            "avg_exposure_momentum": bt_b["exposure"].mean(), "avg_exposure_skip_cell": bt_f["exposure"].mean(),
        })
    strategy = pd.DataFrame(strat_rows)

    # --- by asset (test years) ---
    by_asset = []
    for asset in cfg.ASSETS:
        d = d_test[d_test.index.get_level_values("asset") == asset]
        m = in_lab_mask(d, in_cell)
        by_asset.append({"asset": asset, "n_in_cell": int(m.sum()),
                         "hit_in_cell": d.loc[m, "y"].mean() if m.any() else np.nan,
                         "hit_other": d.loc[~m, "y"].mean(), "n_other": int((~m).sum())})
    by_asset = pd.DataFrame(by_asset).set_index("asset")
    by_asset["gap"] = by_asset["hit_in_cell"] - by_asset["hit_other"]

    summary = pd.DataFrame([
        {"statistic": f"Hit rate in '{label}' minus all other trades, development years",
         **gap_dev, "n": int(m_dev.sum())},
        {"statistic": f"Hit rate in '{label}' minus all other trades, TEST years (one-sided p)",
         **gap_test, "n": int(m_test.sum())},
        {"statistic": "Hit rate in the chosen cell, test years", "estimate": inside_test["hit_rate"],
         "ci_low": inside_test["ci_low"], "ci_high": inside_test["ci_high"], "p_value": np.nan, "n": inside_test["n"]},
        {"statistic": "Hit rate in all other cells, test years", "estimate": outside_test["hit_rate"],
         "ci_low": outside_test["ci_low"], "ci_high": outside_test["ci_high"], "p_value": np.nan, "n": outside_test["n"]},
        {"statistic": "Net Sharpe, momentum that skips the cell minus plain momentum, TEST years",
         "estimate": strategy.loc[strategy["period"] == "test", "difference"].iloc[0],
         "ci_low": strategy.loc[strategy["period"] == "test", "ci_low"].iloc[0],
         "ci_high": strategy.loc[strategy["period"] == "test", "ci_high"].iloc[0],
         "p_value": strategy.loc[strategy["period"] == "test", "p_value"].iloc[0], "n": np.nan},
        {"statistic": "Chance of a worst cell this low among nine cells (development years, time-shift test)",
         "estimate": chance["observed_worst_cell_hit_rate"], "ci_low": np.nan, "ci_high": np.nan,
         "p_value": chance["p_value"], "n": np.nan},
    ]).set_index("statistic")

    return {"cell": chosen, "label": label, "cells": cells_table, "summary": summary,
            "strategy": strategy, "by_asset": by_asset, "chance": chance}


def _window_mask(d: pd.DataFrame, start, end) -> np.ndarray:
    dates = d.index.get_level_values("date")
    m = np.ones(len(d), dtype=bool)
    if start:
        m &= dates >= pd.Timestamp(start)
    if end:
        m &= dates <= pd.Timestamp(end)
    return m


def in_lab_mask(d: pd.DataFrame, in_cell: pd.Series) -> np.ndarray:
    return in_cell.reindex(d.index).fillna(False).to_numpy(dtype=bool)


# ---------------------------------------------------------------------------
# Figure and report
# ---------------------------------------------------------------------------

def fig_interaction(res: dict, base_rate_test: float, name: str = "fig_interaction") -> None:
    import matplotlib.pyplot as plt

    cells = res["cells"]
    dev = cells[cells["period"] == "development"].set_index(["crowding", "weather"])
    test = cells[cells["period"] == "test"].set_index(["crowding", "weather"])
    order = dev["hit_rate"].sort_values().index.tolist()
    y = np.arange(len(order))

    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.55), gridspec_kw={"width_ratios": [1.75, 1]})
    a = ax[0]
    for series, color, marker, dy, lab in ((dev, pl.BLUE, "o", -0.14, "Development 2012-2018"),
                                           (test, pl.ORANGE, "s", 0.14, "Test 2019-2026")):
        h = 100 * series.loc[order, "hit_rate"].to_numpy()
        lo = 100 * series.loc[order, "ci_low"].to_numpy()
        hi = 100 * series.loc[order, "ci_high"].to_numpy()
        a.errorbar(h, y + dy, xerr=[h - lo, hi - h], fmt=marker, color=color, ms=3.5, lw=0.9, capsize=1.5, label=lab)
    a.axvline(100 * base_rate_test, color=pl.GREY, lw=0.8, ls=":")
    a.axvline(50, color=pl.INK, lw=0.6, ls="-", alpha=0.3)
    a.set_yticks(y, [cell_name(*c) for c in order], fontsize=6.5)
    a.set_xlabel("Trades that profit over 4 weeks, % (bars: 95% interval)", fontsize=7.5)
    a.set_title("Do the nine cells replicate?", loc="left", fontsize=8.5)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=7)

    b = ax[1]
    s = res["summary"]
    inside = s.loc["Hit rate in the chosen cell, test years"]
    outside = s.loc["Hit rate in all other cells, test years"]
    for i, (row, color) in enumerate(((inside, pl.ORANGE), (outside, pl.GREY))):
        b.errorbar(100 * row["estimate"], i, xerr=[[100 * (row["estimate"] - row["ci_low"])],
                                                    [100 * (row["ci_high"] - row["estimate"])]],
                   fmt="o", color=color, ms=4, capsize=2.5)
    b.set_yticks([0, 1], ["Chosen\ncell", "All other\ntrades"], fontsize=6.5)
    b.set_ylim(-0.6, 1.6)
    b.axvline(50, color=pl.INK, lw=0.6, alpha=0.3)
    b.set_xlabel("Test years, % profitable", fontsize=7.5)
    b.set_title("Chosen cell vs the rest", loc="left", fontsize=8.5)
    for axx in (a, b):
        axx.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    pl.save(fig, name)


def interaction_report(ds: pd.DataFrame | None = None) -> dict:
    ds = features.load_dataset() if ds is None else ds
    res = interaction_check(ds)
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    save_table(res["cells"].set_index(["period", "crowding", "weather"]), "interaction_cells", "%.3f")
    save_table(res["summary"], "interaction_test", "%.3f")
    res["by_asset"].to_csv(cfg.TABLE_DIR / "interaction_by_asset.csv")
    res["strategy"].to_csv(cfg.TABLE_DIR / "interaction_strategy.csv", index=False)
    test_labels = ds["y"].dropna()
    base = float(test_labels[test_labels.index.get_level_values("date") >= pd.Timestamp(cfg.TEST_START)].mean())
    fig_interaction(res, base)
    return res


def main() -> None:
    res = interaction_report()
    pd.set_option("display.width", 160, "display.max_colwidth", 90, "display.precision", 3)
    print(f"Cell chosen on the development years: {res['label']}\n")
    print(res["summary"].to_string(), "\n")
    print(res["strategy"].round(3).to_string(index=False), "\n")
    print(res["by_asset"].round(3).to_string())
    print("\nSaved results/tables/interaction_*.* and results/figures/fig_interaction.*")


if __name__ == "__main__":
    main()
