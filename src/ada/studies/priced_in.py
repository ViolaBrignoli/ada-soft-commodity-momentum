"""
priced_in.py
============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in AI_USE.md and in the appendix of the paper).

Exploratory study: IS WEATHER ALREADY IN THE PRICE BY THE TIME A FORECAST COULD USE IT?

A weather anomaly can only help a forecast if prices have not yet reacted to it. This study compares two links for each
commodity and each weather variable (rain, temperature, water balance), using the same weather features as the models:

  * with the PAST   the rank correlation between the anomaly over the last k weeks (k = 4 and 13) and the volatility-
                    scaled price return over the same k weeks (the contemporaneous link: has the market reacted?);
  * with the FUTURE the rank correlation between the same anomaly and the volatility-scaled return over the next
                    4 weeks, and over the next 13 weeks (the predictive link: is there anything left to forecast?).

The summary is the mean absolute correlation over the 21 commodity x variable pairs for each link. Its reference is a
time-shift null: the weather series of every commodity is moved by the same random number of weeks (52 or more, in a
circle) against the returns, which keeps the autocorrelation of both and destroys any link. The interval of the difference between two links is a 95% circular block
bootstrap over weeks (all commodities of a week together), computed on the ranks of the full sample.

STATUS. Descriptive and exploratory. It does not test whether weather is priced efficiently; it asks whether the
pattern of the main results (weather features add nothing to a price-based forecast) is what a market that reacts
quickly to weather would produce.

Run:    PYTHONPATH=src python -m ada.studies.priced_in
Needs:  data/processed/dataset.csv (stage 2)
Writes: results/tables/priced_in_pairs.csv, priced_in_summary.csv, results/figures/fig_priced_in.*
"""

import argparse

import numpy as np
import pandas as pd

from ada import config as cfg
from ada.evaluate import evaluation as ev
from ada.prep import features
from ada.report import plotting as pl
from ada.report.report import save_table

VARIABLES = {"precip": "rain", "temp": "temperature", "water": "water balance"}
WINDOWS = (4, 13)                     # weeks over which the anomaly is measured
FORWARD = (4, 13)                     # weeks ahead over which the future return is measured
MIN_SHIFT = 52                        # the time-shift null moves the weather by at least a year


def build_panel(ds: pd.DataFrame) -> pd.DataFrame:
    """One row per (date, asset) with the volatility-scaled forward returns added; rows without them are dropped later."""
    d = ds.reset_index().sort_values(["asset", "date"]).copy()
    lp = np.log(d["price"])
    g = lp.groupby(d["asset"])
    for h in FORWARD:
        ahead = g.shift(-h) - lp
        gap = d.groupby("asset")["date"].shift(-h) - d["date"]
        ahead = ahead.where(gap == pd.Timedelta(weeks=h))              # only when the rows really are h weeks apart
        d[f"fwd_{h}"] = ahead / (d["vol_26"] * np.sqrt(h / cfg.WEEKS_PER_YEAR))
    return d


def _ranks(x: pd.Series) -> np.ndarray:
    return x.rank().to_numpy()


def _columns(k: int) -> dict:
    """Weather columns of window k and the three return columns it is compared with."""
    return {"weather": [f"{v}_z_{k}" for v in VARIABLES], "returns": [f"mom_{k}", "fwd_4", "fwd_13"]}


def _link_names(k: int) -> list[str]:
    return [f"past {k} weeks", "next 4 weeks", "next 13 weeks"]


def pair_correlations(panel: pd.DataFrame, k: int, rows: dict[str, np.ndarray] | None = None,
                      shift: int = 0, ranks: dict | None = None) -> np.ndarray:
    """Spearman correlations, shape (commodity, variable, link), from ranks computed once on the full sample."""
    cols = _columns(k)
    out = np.full((len(cfg.ASSETS), len(VARIABLES), 3), np.nan)
    for i, asset in enumerate(cfg.ASSETS):
        r = ranks[(asset, k)]                                            # (rows, 3 weather + 3 return) in date order
        idx = np.arange(len(r)) if rows is None else rows[asset]
        w, y = r[idx][:, :3], r[idx][:, 3:]
        if shift:
            w = np.roll(r[:, :3], shift, axis=0)[idx]
        if len(idx) < 30:
            continue
        c = np.corrcoef(np.hstack([w, y]).T)
        out[i] = c[:3, 3:]
    return out


def _prepare(panel: pd.DataFrame, k: int) -> dict:
    cols = _columns(k)
    need = cols["weather"] + cols["returns"]
    ranks, dates = {}, {}
    for asset in cfg.ASSETS:
        a = panel[panel["asset"] == asset].dropna(subset=need)
        ranks[(asset, k)] = np.column_stack([_ranks(a[c]) for c in need])
        dates[(asset, k)] = a["date"].to_numpy()
    return ranks, dates


def analyse(panel: pd.DataFrame, draws: int = cfg.AUC_BOOTSTRAP_DRAWS, shifts: int = 500, seed: int = cfg.SEED):
    """Pair table and summary for both windows."""
    rng = np.random.default_rng(seed)
    pair_rows, summary_rows = [], []
    for k in WINDOWS:
        ranks, dates = _prepare(panel, k)
        all_dates = np.sort(np.unique(np.concatenate([dates[(a, k)] for a in cfg.ASSETS])))
        row_of_date = {a: np.full(len(all_dates), -1) for a in cfg.ASSETS}
        for a in cfg.ASSETS:
            row_of_date[a][np.searchsorted(all_dates, dates[(a, k)])] = np.arange(len(dates[(a, k)]))
        point = pair_correlations(panel, k, ranks=ranks)
        # circular block bootstrap over weeks, all commodities of a week together
        boot = np.empty((draws,) + point.shape)
        mean_abs = np.empty((draws, 3))
        for b in range(draws):
            sample = ev.circular_block_indices(len(all_dates), cfg.BOOTSTRAP_BLOCK, rng)
            rows = {a: row_of_date[a][sample][row_of_date[a][sample] >= 0] for a in cfg.ASSETS}
            boot[b] = pair_correlations(panel, k, rows=rows, ranks=ranks)
            mean_abs[b] = np.nanmean(np.abs(boot[b]), axis=(0, 1))
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        links = _link_names(k)
        for i, a in enumerate(cfg.ASSETS):
            for j, v in enumerate(VARIABLES.values()):
                for m, link in enumerate(links):
                    pair_rows.append({"window_weeks": k, "commodity": a, "variable": v, "link": link,
                                      "rho": point[i, j, m], "ci_low": lo[i, j, m], "ci_high": hi[i, j, m]})
        # time-shift null for the mean absolute correlation
        n_min = min(len(ranks[(a, k)]) for a in cfg.ASSETS)
        null = np.empty((shifts, 3))
        for s in range(shifts):
            lag = int(rng.integers(MIN_SHIFT, n_min - MIN_SHIFT))
            null[s] = np.nanmean(np.abs(pair_correlations(panel, k, shift=lag, ranks=ranks)), axis=(0, 1))
        obs = np.nanmean(np.abs(point), axis=(0, 1))
        for m, link in enumerate(links):
            summary_rows.append({
                "window_weeks": k, "link": link, "mean_abs_rho": obs[m], "ci_low": np.nan, "ci_high": np.nan,   # |.| is biased up in a bootstrap: judged against the null instead
                "null_median": np.median(null[:, m]), "null_p95": np.percentile(null[:, m], 95),
                "p_shift": float((1 + (null[:, m] >= obs[m]).sum()) / (shifts + 1))})
        past, fwd4 = mean_abs[:, 0], mean_abs[:, 1]
        summary_rows.append({
            "window_weeks": k, "link": "past minus next 4 weeks", "mean_abs_rho": obs[0] - obs[1],
            "ci_low": np.percentile(past - fwd4, 2.5), "ci_high": np.percentile(past - fwd4, 97.5),
            "null_median": np.nan, "null_p95": np.nan, "p_shift": np.nan})
    return pd.DataFrame(pair_rows), pd.DataFrame(summary_rows)


def fig_priced_in(pairs: pd.DataFrame, summary: pd.DataFrame, k: int = 13, name: str = "fig_priced_in") -> None:
    """(a) correlation with the past against correlation with the next 4 weeks, 21 pairs; (b) mean absolute correlation."""
    import matplotlib.pyplot as plt

    p = pairs[pairs["window_weeks"] == k]
    past = p[p["link"] == f"past {k} weeks"].set_index(["commodity", "variable"])["rho"]
    nxt = p[p["link"] == "next 4 weeks"].set_index(["commodity", "variable"])["rho"]
    colours = {"rain": pl.BLUE, "temperature": pl.ORANGE, "water balance": pl.GREEN}
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    for v, c in colours.items():
        sel = [i for i in past.index if i[1] == v]
        ax[0].scatter(past.loc[sel], nxt.loc[sel], s=26, color=c, label=v, zorder=3)
    lim = 0.32
    ax[0].axhline(0, color=pl.INK, lw=0.7)
    ax[0].axvline(0, color=pl.INK, lw=0.7)
    ax[0].set_xlim(-lim, lim)
    ax[0].set_ylim(-lim, lim)
    ax[0].set_xlabel(f"Rank correlation with the price return of the SAME {k} weeks")
    ax[0].set_ylabel("Rank correlation with the NEXT 4 weeks")
    ax[0].set_title("(a) One dot per commodity and weather variable", loc="left", fontsize=9)
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=3, columnspacing=0.8, handletextpad=0.2)
    s = summary[(summary["window_weeks"] == k) & (~summary["link"].str.contains("minus"))].reset_index(drop=True)
    x = np.arange(len(s))
    ax[1].bar(x, s["mean_abs_rho"], color=[pl.BLUE, pl.GREY, pl.GREY], width=0.55, zorder=2)
    for xi, (_, r) in zip(x, s.iterrows()):
        ax[1].plot([xi - 0.34, xi + 0.34], [r["null_median"]] * 2, color=pl.INK, lw=1.2, ls=":", zorder=4,
                   label="Median under the time-shift null" if xi == 0 else None)
        ax[1].plot([xi - 0.34, xi + 0.34], [r["null_p95"]] * 2, color=pl.ORANGE, lw=1.6, zorder=4,
                   label="95th percentile under the null" if xi == 0 else None)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([f"{k} weeks\nbefore", "next\n4 weeks", "next\n13 weeks"], fontsize=8)
    ax[1].set_ylabel("Mean absolute rank correlation (21 pairs)")
    ax[1].set_title("(b) Average strength against chance", loc="left", fontsize=9)
    ax[1].set_ylim(0, 0.15)
    ax[1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    pl.save(fig, name)


def run(quick: bool = False) -> dict:
    ds = features.load_dataset()
    panel = build_panel(ds)
    pairs, summary = analyse(panel, draws=200 if quick else cfg.AUC_BOOTSTRAP_DRAWS, shifts=100 if quick else 500)
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    save_table(pairs.set_index(["window_weeks", "commodity", "variable", "link"]), "priced_in_pairs")
    save_table(summary.set_index(["window_weeks", "link"]), "priced_in_summary")
    fig_priced_in(pairs, summary)
    print(summary.round(3).to_string(index=False))
    return {"pairs": pairs, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Is weather already in the price?")
    parser.add_argument("--quick", action="store_true", help="200 bootstrap draws and 100 shifts (a first look).")
    run(parser.parse_args().quick)


if __name__ == "__main__":
    main()
