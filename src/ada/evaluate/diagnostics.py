"""
diagnostics.py
==============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Explains WHY the forecasts and strategies behave as they do. All of this is
descriptive: nothing here feeds back into the trading rules.

  * crowding_pca      PCA of the commodities' crowding z-scores: is there
                      one common "speculators are all-in" factor? (PCA lecture)
  * fit_regimes       Gaussian-mixture clustering of market conditions
                      (volatility, crowding in the trend's direction, weather
                      shock, trend strength). Fitted on the DEV period only,
                      then applied to the test period, so regimes are found
                      out-of-sample. (Clustering lecture)
  * regime_table      how often momentum works in each regime
  * logit_coefficients  standardised coefficients of a logistic regression,
                      for interpretation of direction and relative size
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from ada import config as cfg
from ada.evaluate import evaluation as ev
from ada.evaluate import strategies as st


# ---------------------------------------------------------------------------
# PCA: a common crowding factor
# ---------------------------------------------------------------------------

def crowding_pca(ds: pd.DataFrame) -> dict:
    """
    PCA on the weekly crowding z-scores of the commodities (weeks where
    all of them exist). PC1 is oriented so that its loadings sum to a positive
    number: a high PC1 then means "speculators are net long across the board".
    """
    z = st.wide(ds, "crowd_z").dropna()
    pca = PCA(n_components=len(cfg.ASSETS)).fit(z)
    components = pca.components_.copy()
    if components[0].sum() < 0:
        components[0] = -components[0]
    names = [f"PC{i + 1}" for i in range(len(cfg.ASSETS))]
    scores = z.to_numpy() @ components.T - (pca.mean_ @ components.T)
    return {
        "explained": pd.Series(pca.explained_variance_ratio_, index=names),
        "loadings": pd.DataFrame(components.T, index=cfg.ASSETS, columns=names),
        "pc1": pd.Series(scores[:, 0], index=z.index, name="pc1"),
    }


def payoff_by_pc1_bucket(ds: pd.DataFrame, pc1: pd.Series, buckets: int = 5) -> pd.DataFrame:
    """
    Success of momentum trades by level of the common crowding factor, seen
    from the trade's own side: PC1 x side is high when speculators are crowded
    in the direction of the trade (long-crowded and a long trade, or the
    reverse). Rows are sorted into equal-sized buckets Q1 (least crowded with
    the trend) to Q5 (most crowded with the trend).
    """
    d = ds[["side", "y", "z_payoff"]].dropna().reset_index()
    d["factor"] = d["side"] * d["date"].map(pc1)
    d = d.dropna(subset=["factor"])
    d["bucket"] = pd.qcut(d["factor"], buckets, labels=[f"Q{i + 1}" for i in range(buckets)])
    return d.groupby("bucket", observed=True).agg(
        n=("y", "size"), hit_rate=("y", "mean"), mean_z_payoff=("z_payoff", "mean"))


# ---------------------------------------------------------------------------
# Gaussian-mixture regimes
# ---------------------------------------------------------------------------

def regime_inputs(ds: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=ds.index)
    x["volatility"] = ds["vol_26"]
    x["crowding_with_trend"] = ds["dir_crowd_z"]
    x["weather_shock"] = np.sqrt(ds["precip_z_13"] ** 2 + ds["temp_z_13"] ** 2)
    x["trend_strength"] = ds["mom_52"].abs()
    return x


def fit_regimes(ds: pd.DataFrame, k_range=range(2, 6)) -> tuple[pd.Series, pd.DataFrame]:
    """
    Fit Gaussian mixtures with k = 2..5 components on the development period,
    keep the k with the lowest BIC, and label every row. Regimes are numbered
    by increasing average volatility so the numbering is stable and readable.
    """
    x = regime_inputs(ds)
    dates = ds.index.get_level_values("date")
    dev = dates <= pd.Timestamp(f"{cfg.DEV_YEARS[-1]}-12-31")
    scaler = StandardScaler().fit(x[dev])
    xs = scaler.transform(x)

    bic, fits = {}, {}
    for k in k_range:
        gm = GaussianMixture(k, covariance_type="full", n_init=5, random_state=cfg.SEED).fit(xs[dev])
        bic[k], fits[k] = gm.bic(xs[dev]), gm
    best = min(bic, key=bic.get)
    labels = pd.Series(fits[best].predict(xs), index=ds.index)
    order = x["volatility"].groupby(labels).mean().sort_values().index
    labels = labels.map({old: new + 1 for new, old in enumerate(order)}).rename("regime")
    return labels, pd.Series(bic, name="BIC").to_frame()


def regime_table(ds: pd.DataFrame, regimes: pd.Series, start=None, end=None) -> pd.DataFrame:
    """Per regime: size, momentum hit rate, mean payoff (block-bootstrap CI), typical conditions."""
    d = ds.join(regimes).join(regime_inputs(ds), rsuffix="_r")
    d = ev.in_window(d.reset_index().set_index("date"), start, end)
    rows = []
    for regime, g in d.groupby("regime"):
        labelled = g.dropna(subset=["y"])
        weekly = labelled.groupby(level=0)["z_payoff"].mean()
        rng = np.random.default_rng(cfg.SEED)
        means = [weekly.to_numpy()[ev.circular_block_indices(len(weekly), cfg.BOOTSTRAP_BLOCK, rng)].mean()
                 for _ in range(2000)] if len(weekly) > cfg.BOOTSTRAP_BLOCK else [np.nan]
        rows.append({
            "regime": int(regime), "n": len(labelled), "share_%": 100 * len(g) / len(d),
            "hit_rate_%": 100 * labelled["y"].mean(),
            "mean_z_payoff": labelled["z_payoff"].mean(),
            "ci_low": np.nanpercentile(means, 2.5), "ci_high": np.nanpercentile(means, 97.5),
            "volatility": g["volatility"].mean(), "crowding_with_trend": g["crowding_with_trend"].mean(),
            "weather_shock": g["weather_shock"].mean(), "trend_strength": g["trend_strength"].mean(),
        })
    return pd.DataFrame(rows).set_index("regime")


# ---------------------------------------------------------------------------
# Direct answer to the research question: crowding x weather
# ---------------------------------------------------------------------------

def two_way_table(ds: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """
    Momentum success by crowding (rows) and weather shock (columns).

    Crowding = how crowded speculators are IN THE DIRECTION of the trade
    (dir_crowd_z): low / medium / high. Weather shock = size of the 13-week
    weather anomaly in the growing regions: calm / moderate / severe.
    The tercile cut-offs are computed on the development years only and then
    held fixed, so the grid is the same in every period it is shown for.
    Each cell shows the number of trades, the share that profit over 4 weeks,
    and the mean standardised payoff.
    """
    shock = regime_inputs(ds)["weather_shock"]
    crowd = ds["dir_crowd_z"]
    dev = ds.index.get_level_values("date") <= pd.Timestamp(f"{cfg.DEV_YEARS[-1]}-12-31")
    cuts_c = np.nanquantile(crowd[dev], [1 / 3, 2 / 3])
    cuts_s = np.nanquantile(shock[dev], [1 / 3, 2 / 3])
    d = ds[["y", "z_payoff"]].copy()
    d["crowding"] = pd.Categorical(np.array(["low", "medium", "high"])[np.searchsorted(cuts_c, crowd)],
                                   categories=["low", "medium", "high"], ordered=True)
    d["weather"] = pd.Categorical(np.array(["calm", "moderate", "severe"])[np.searchsorted(cuts_s, shock)],
                                  categories=["calm", "moderate", "severe"], ordered=True)
    d = d.dropna(subset=["y"])
    d = ev.in_window(d.reset_index().set_index("date"), start, end)
    out = d.groupby(["crowding", "weather"], observed=True).agg(
        n=("y", "size"), hit_rate=("y", "mean"), mean_z_payoff=("z_payoff", "mean"))
    out["hit_rate"] *= 100
    return out


# ---------------------------------------------------------------------------
# Interpretation of the logistic model
# ---------------------------------------------------------------------------

def logit_coefficients(ds: pd.DataFrame, fset: str = "PCWF", until: str = f"{cfg.DEV_YEARS[-1]}-12-31") -> pd.Series:
    """
    Standardised logistic-regression coefficients on all labelled rows up to
    `until`. A positive coefficient means a higher value of the feature goes
    with a higher chance that the momentum trade profits. Descriptive only.
    """
    feats = cfg.FEATURE_SETS[fset]
    dates = ds.index.get_level_values("date")
    d = ds[(dates <= pd.Timestamp(until)) & ds["y"].notna()]
    x = np.clip(StandardScaler().fit_transform(d[feats]), -5, 5)
    model = LogisticRegression(C=0.1, max_iter=2000).fit(x, d["y"].astype(int))
    return pd.Series(model.coef_[0], index=feats, name="coefficient").sort_values()
