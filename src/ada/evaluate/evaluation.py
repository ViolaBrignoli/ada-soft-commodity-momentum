"""
evaluation.py
=============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Performance metrics and statistical tests.

Two kinds of evidence are produced:

  1. FORECAST QUALITY of each model: AUC (does the score rank profitable
     momentum trades above unprofitable ones?), Brier score and log loss for
     the classifiers.
  2. STRATEGY QUALITY after costs: annualised return, volatility, Sharpe
     ratio, maximum drawdown, turnover.

INFERENCE. Weekly returns are autocorrelated (4-week overlapping trades)
and the sample is short, so naive standard errors would be too optimistic.
Differences in Sharpe ratio, and in AUC, are therefore tested with a
paired circular block bootstrap (blocks of 13 weeks, whole weeks resampled
together so the commodities of a week stay together). Reference for
the idea of a bootstrap test of Sharpe differences: Ledoit and Wolf (2008),
"Robust performance hypothesis testing with the Sharpe ratio", J. Empirical
Finance. This implementation is simpler (not studentised).
"""

import contextlib

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from ada import config as cfg

PERIODS = cfg.WEEKS_PER_YEAR


@contextlib.contextmanager
def annualisation(periods: int):
    """Temporarily annualise Sharpe ratios and returns with `periods` observations per year (252 for daily returns)."""
    global PERIODS
    old, PERIODS = PERIODS, periods
    try:
        yield
    finally:
        PERIODS = old


# ---------------------------------------------------------------------------
# Strategy metrics
# ---------------------------------------------------------------------------

def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return np.nan if sd == 0 or len(x) < 2 else x.mean() / sd * np.sqrt(PERIODS)


def in_window(df, start=None, end=None):
    """Restrict a date-indexed table to [start, end]."""
    return df.loc[start:end] if (start or end) else df


def perf_stats(bt: pd.DataFrame) -> pd.Series:
    """
    Performance of one strategy.

    Strategies with weak convictions hold small positions, so their native
    returns and drawdowns are tiny and not comparable. The Sharpe ratio is
    not affected by position size, and the other columns are therefore shown
    AT A COMMON RISK: every strategy rescaled to the 10% volatility target, as
    an investor who levers each strategy to the same risk would see it.
    Native volatility and exposure are reported so nothing is hidden.
    """
    net, gross = bt["net"], bt["gross"]
    native_vol = net.std(ddof=1) * np.sqrt(PERIODS)
    k = cfg.TARGET_VOL / native_vol if native_vol > 0 else np.nan
    cum = (1 + k * net).cumprod()
    return pd.Series({
        "sharpe_net": sharpe(net),
        "sharpe_gross": sharpe(gross),
        "ann_return_%_at_10vol": 100 * k * net.mean() * PERIODS,
        "max_drawdown_%_at_10vol": 100 * (cum / cum.cummax() - 1).min(),
        "turnover_per_year_at_10vol": k * bt["turnover"].mean() * PERIODS,
        "native_ann_vol_%": 100 * native_vol,
        "native_avg_exposure": bt["exposure"].mean(),
        "weeks_with_gain_%": 100 * (net > 0).mean(),
        "weeks": len(net),
    })


def performance_table(strategies: dict[str, pd.DataFrame], start=None, end=None, keys=None) -> pd.DataFrame:
    keys = keys or list(strategies)
    rows = {k: perf_stats(in_window(strategies[k], start, end)) for k in keys}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Block bootstrap
# ---------------------------------------------------------------------------

def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Indices 0..n-1 resampled in circular blocks of length `block`."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def _bootstrap_p(boot: np.ndarray, observed: float) -> float:
    """
    Two-sided p-value: how often a bootstrap draw, centred on its own mean,
    is at least as far from zero as the observed statistic. The +1 keeps the
    value above zero (the smallest possible is 1 / (draws + 1)).
    """
    boot = boot[~np.isnan(boot)]
    extreme = np.abs(boot - boot.mean()) >= abs(observed)
    return float((1 + extreme.sum()) / (len(boot) + 1))


def bootstrap_sharpe(a: pd.Series, b: pd.Series | None = None, block: int = cfg.BOOTSTRAP_BLOCK,
                     draws: int = cfg.BOOTSTRAP_DRAWS, seed: int = cfg.SEED) -> dict:
    """
    Sharpe ratio of `a` (or the difference Sharpe(a) - Sharpe(b)) with a 95%
    confidence interval and a two-sided p-value (null: no difference / zero).
    """
    if b is not None:
        both = pd.concat([a, b], axis=1, join="inner").dropna()
        x, y = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
        stat = lambda i: sharpe(x[i]) - sharpe(y[i])
    else:
        x = a.dropna().to_numpy()
        stat = lambda i: sharpe(x[i])
    n = len(x)
    rng = np.random.default_rng(seed)
    observed = stat(np.arange(n))
    boot = np.array([stat(circular_block_indices(n, block, rng)) for _ in range(draws)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    p = _bootstrap_p(boot, observed)
    return {"estimate": observed, "ci_low": lo, "ci_high": hi, "p_value": p, "weeks": n}


# ---------------------------------------------------------------------------
# Forecast quality
# ---------------------------------------------------------------------------

def labelled_predictions(pred: pd.DataFrame, ds: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Predictions joined with what actually happened, only where the label is known."""
    df = pred.join(ds[["y", "z_payoff"]], how="inner").dropna(subset=["y"])
    dates = df.index.get_level_values("date")
    mask = np.ones(len(df), dtype=bool)
    if start:
        mask &= dates >= pd.Timestamp(start)
    if end:
        mask &= dates <= pd.Timestamp(end)
    return df[mask]


def classification_table(pred: pd.DataFrame, ds: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    df = labelled_predictions(pred, ds, start, end)
    rows = []
    for (model, fset), d in df.groupby(["model", "fset"]):
        row = {"model": model, "fset": fset, "n": len(d), "base_rate": d["y"].mean(),
               "auc": roc_auc_score(d["y"], d["score"])}
        if d["score"].between(0, 1).all() and model in ("logit", "hgb", "lstm"):
            p = d["score"].clip(1e-6, 1 - 1e-6)
            row["brier"] = brier_score_loss(d["y"], p)
            row["brier_baseline"] = d["y"].mean() * (1 - d["y"].mean())
            row["log_loss"] = log_loss(d["y"], p)
        rows.append(row)
    return pd.DataFrame(rows).set_index(["model", "fset"])


def holm_adjust(p_values) -> np.ndarray:
    """
    Holm (1979) step-down adjustment of a family of p-values: controls the chance of at least one false
    positive among them without assuming independence. The smallest p-value is multiplied by the number
    of tests, the next by one fewer, and so on; the result never decreases along the sorted order and is
    capped at 1. NaN stays NaN and is not counted.
    """
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def paired_auc_gap(d: pd.DataFrame, block: int = cfg.BOOTSTRAP_BLOCK,
                   draws: int = cfg.AUC_BOOTSTRAP_DRAWS, seed: int = cfg.SEED) -> dict:
    """
    AUC(a) - AUC(b) on the same trades, block-bootstrapped over weeks.

    `d` is indexed by (date, asset) and holds two score columns `a` and `b` and the outcome `y`.
    Whole weeks are resampled together (circular blocks), so the commodities of a week and the
    4-week overlap of the labels stay together.
    """
    d = d.sort_index()
    dates = d.index.get_level_values("date").to_numpy()
    _, first = np.unique(dates, return_index=True)
    weeks = np.split(np.arange(len(d)), first[1:])
    ya, sa, sb = d["y"].to_numpy(), d["a"].to_numpy(), d["b"].to_numpy()

    def stat(week_idx):
        rows = np.concatenate([weeks[w] for w in week_idx])
        if len(np.unique(ya[rows])) < 2:
            return np.nan
        return roc_auc_score(ya[rows], sa[rows]) - roc_auc_score(ya[rows], sb[rows])

    rng = np.random.default_rng(seed)
    observed = stat(np.arange(len(weeks)))
    boot = np.array([stat(circular_block_indices(len(weeks), block, rng)) for _ in range(draws)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"auc_diff": observed, "ci_low": lo, "ci_high": hi,
            "p_value": _bootstrap_p(boot, observed), "weeks": len(weeks)}


def bootstrap_auc_diff(pred: pd.DataFrame, ds: pd.DataFrame, model: str, fset_a: str, fset_b: str,
                       start=None, end=None, block: int = cfg.BOOTSTRAP_BLOCK,
                       draws: int = cfg.AUC_BOOTSTRAP_DRAWS, seed: int = cfg.SEED) -> dict:
    """AUC(fset_a) - AUC(fset_b) for one model, block-bootstrapped over weeks."""
    df = labelled_predictions(pred[pred["model"] == model], ds, start, end)
    a = df[df["fset"] == fset_a]["score"].rename("a")
    b = df[df["fset"] == fset_b]["score"].rename("b")
    y = df[df["fset"] == fset_a]["y"].rename("y")
    d = pd.concat([a, b, y], axis=1, join="inner")
    return {"model": model, "comparison": f"{fset_a} minus {fset_b}",
            **paired_auc_gap(d, block, draws, seed)}


# ---------------------------------------------------------------------------
# Choosing the headline strategy WITHOUT looking at the test period
# ---------------------------------------------------------------------------

def select_headline(strategies: dict[str, pd.DataFrame], fset: str = "PCWF", mode: str = "filter") -> str:
    """
    The ML strategy with the highest net Sharpe ratio over the DEVELOPMENT
    years (2012-2018) among the models using feature set `fset`. Fixing the
    rule in advance, and applying it to the development years only, means the
    test period never influences which result is called the headline.
    """
    dev_start, dev_end = f"{cfg.DEV_YEARS[0]}-01-01", f"{cfg.DEV_YEARS[-1]}-12-31"
    candidates = [k for k in strategies if k.endswith(f"|{fset}|{mode}")]
    scores = {k: sharpe(in_window(strategies[k], dev_start, dev_end)["net"]) for k in candidates}
    return max(scores, key=scores.get)
