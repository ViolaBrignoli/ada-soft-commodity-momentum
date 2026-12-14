"""
sample_size.py
==============

Stage 5 (supplementary, fake data): how many training rows does a model need to find a crowding x weather pattern?

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

WHY. In the real data the flexible models do not improve on prices alone. Two readings
are possible: the pattern does not exist, or it exists but the models cannot learn it from
the amount of data available (see stacking.py for the training sizes of the real study: rows and effective independent windows).
This study separates them in a controlled world where the pattern is known to exist.

THE SIMULATED WORLD (a stylised copy, not the real data).
  * every feature of the PCWF set, with the same names and the same kinds of dependence
    (direction-adjusted copies, 4- and 13-week weather anomalies); only precipitation, temperature and crowding
    carry the planted pattern, the other signals (water balance, frost, heat, ENSO, currencies) are noise;
  * a profitable-trade probability Phi(mu), where mu contains
      - a small linear price effect,
      - a "dead" cell: low crowding with the trend + severe weather shock -> hit rate about
        39% instead of 51%,
      - a "good" cell: high crowding with the trend + severe weather shock -> about 57%.
    The two sizes are the ones seen in the development and test years of the real data
    (diagnostics.two_way_table); the multiplier `effect` scales them (1 = as observed).
  * everything else is noise, as in the real data.
The best any model could do is the oracle AUC computed from the true probabilities.

WHAT IS DONE. For each training size and effect size, many fresh worlds are drawn; each model is
fitted on `n` rows and scored on 20,000 fresh rows. The result is the average out-of-sample AUC
by training size, and the share of the oracle's edge over 0.5 that the model captures. Models:
the project's ridge, lasso, logistic regression, gradient boosting and Gaussian process (only up to
2,000 rows: it is cubic in the sample size), plus the structured model of structured.py, which is
told the hypothesis. The LSTM is not included (it needs time series, not independent rows).

READING THE RESULT. If the flexible models capture little of the edge at the size of the real study but more
at 16,000, the real-data null is what small samples produce even when the pattern exists. If the
structured model captures it with far fewer rows, the lesson is that prior knowledge substitutes for
data. This does NOT show that the pattern is real in the market: it shows what could be learned if it were.

LIMITS. One stylised design (two effect cells); independent rows (no overlapping labels or
trending volatility); a structured model whose form matches the planted effect by construction.

Run:   PYTHONPATH=src python -m ada.studies.sample_size            # a few minutes on 2 cores
       PYTHONPATH=src python -m ada.studies.sample_size --quick    # fewer replicates
Writes: results/tables/sample_size.*, sample_size_rows_needed.csv, results/figures/fig_sample_size.*
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from ada import config as cfg
from ada.forecast import models
from ada.report import plotting as pl
from ada.studies import structured
from ada.report.report import save_table

SIZES = (500, 1000, 2000, 4000, 8000, 16000)
EFFECTS = (1.0, 2.0)                      # 1 = the cell hit rates seen in the real data
REPLICATES = 12
N_TEST = 20000
MODEL_NAMES = ("ridge", "lasso", "logit", "hgb", "gp", "structured")
GP_MAX_N = 2000
SEED_BASE = 20_000
TARGET_SHARE = 0.5                        # "enough rows" = the model captures half of the oracle's edge

# Cell sizes taken from the real data: hit rates in the two cells that stood out.
BASE_RATE, LOW_SEVERE_RATE, HIGH_SEVERE_RATE = 0.51, 0.39, 0.57
DELTA_LOW_SEVERE = norm.ppf(LOW_SEVERE_RATE) - norm.ppf(BASE_RATE)
DELTA_HIGH_SEVERE = norm.ppf(HIGH_SEVERE_RATE) - norm.ppf(BASE_RATE)
# Cut-offs of the cells for N(0,1) crowding and a shock sqrt(z1^2 + z2^2) (Rayleigh): the terciles.
CROWD_CUT = norm.ppf(2 / 3)               # about +0.43; low crowding is below -CROWD_CUT, high above +CROWD_CUT
SHOCK_CUT = np.sqrt(-2 * np.log(1 - 2 / 3))   # upper tercile of the Rayleigh distribution: "severe"


# ---------------------------------------------------------------------------
# The simulated world
# ---------------------------------------------------------------------------

def simulate(n: int, effect: float, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    """n independent rows with the project's feature names, and the true probability that each trade profits."""
    side = rng.choice([-1.0, 1.0], n)
    trend = rng.standard_normal(n)
    mom = {h: 0.6 * trend + 0.8 * rng.standard_normal(n) for h in cfg.MOM_HORIZONS}
    d = pd.DataFrame({"vol_26": 0.3 * np.exp(0.3 * rng.standard_normal(n))})
    for h in cfg.MOM_HORIZONS:
        d[f"mom_{h}"] = mom[h]
    for h in (4, 13, 26):
        d[f"dir_mom_{h}"] = side * mom[h]

    dir_crowd = rng.standard_normal(n)
    chg = rng.standard_normal(n)
    d["crowd_z"], d["dir_crowd_z"] = side * dir_crowd, dir_crowd
    d["crowd_chg_4"], d["dir_crowd_chg_4"] = side * chg, chg
    d["oi_growth_13"] = 0.1 * rng.standard_normal(n)

    for name in ("precip", "temp"):
        z4 = rng.standard_normal(n)
        z13 = np.sqrt(0.25) * z4 + np.sqrt(0.75) * rng.standard_normal(n)
        d[f"{name}_z_4"], d[f"{name}_z_13"] = z4, z13
        d[f"dir_{name}_z_4"], d[f"dir_{name}_z_13"] = side * z4, side * z13

    # The other signals of the project (water balance, frost, heat, ENSO, currencies) are pure noise in this world:
    # the study asks what a model can learn about the crowding x weather pattern when it must also sift through them.
    for name in cfg.DIRECTION_BASES:
        if name not in d.columns and f"dir_{name}" not in d.columns:
            x = rng.standard_normal(n)
            d[name] = x
            d[f"dir_{name}"] = side * x
    for name in cfg.FEATURE_SETS[cfg.FULL_SET]:
        if name not in d.columns:
            d[name] = rng.standard_normal(n)

    shock = np.sqrt(d["precip_z_13"] ** 2 + d["temp_z_13"] ** 2)
    severe = shock > SHOCK_CUT
    mu = (norm.ppf(BASE_RATE) - 0.05 * d["dir_mom_4"] + 0.04 * d["dir_mom_13"]
          + effect * (DELTA_LOW_SEVERE * ((dir_crowd < -CROWD_CUT) & severe)
                      + DELTA_HIGH_SEVERE * ((dir_crowd > CROWD_CUT) & severe)))
    latent = mu + rng.standard_normal(n)
    d["y"] = (latent > 0).astype(float)
    d["z_payoff"] = np.clip(latent, -cfg.TARGET_CLIP, cfg.TARGET_CLIP)
    return d, norm.cdf(mu.to_numpy())


def fit_score(name: str, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    feats = cfg.FEATURE_SETS[cfg.FULL_SET]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "structured":
            out = structured.StructuredLogit().fit_predict(train, test, cfg.PRICE_FEATURES)
        else:
            out = models.make_model(name).fit_predict(train, test, feats)
    return out["score"].to_numpy()


def one_world(n: int, effect: float, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    train, _ = simulate(n, effect, rng)
    test, p_true = simulate(N_TEST, effect, rng)
    rows = [{"n": n, "effect": effect, "seed": seed, "model": "oracle", "auc": roc_auc_score(test["y"], p_true)}]
    for name in MODEL_NAMES:
        if name == "gp" and n > GP_MAX_N:
            continue
        rows.append({"n": n, "effect": effect, "seed": seed, "model": name,
                     "auc": roc_auc_score(test["y"], fit_score(name, train, test))})
    return rows


# ---------------------------------------------------------------------------
# Study, summary, figure
# ---------------------------------------------------------------------------

def run_study(sizes=SIZES, effects=EFFECTS, replicates=REPLICATES, n_jobs=-1) -> pd.DataFrame:
    jobs = [(n, e, SEED_BASE + 1000 * i + 100 * j + r)
            for i, e in enumerate(effects) for j, n in enumerate(sizes) for r in range(replicates)]
    out = Parallel(n_jobs=n_jobs)(delayed(one_world)(n, e, s) for n, e, s in jobs)
    return pd.DataFrame([row for rows in out for row in rows])


def summarise(worlds: pd.DataFrame) -> pd.DataFrame:
    g = worlds.groupby(["effect", "model", "n"])["auc"]
    s = pd.DataFrame({"mean_auc": g.mean(), "sd_auc": g.std(), "worlds": g.size()}).reset_index()
    oracle = s[s["model"] == "oracle"].set_index(["effect", "n"])["mean_auc"].rename("oracle_auc")
    s = s.join(oracle, on=["effect", "n"])
    s["share_of_oracle_edge"] = (s["mean_auc"] - 0.5) / (s["oracle_auc"] - 0.5)
    return s


def rows_needed(summary: pd.DataFrame, target: float = TARGET_SHARE) -> pd.DataFrame:
    """Smallest training size at which each model captures `target` of the oracle's edge (NaN: never on the grid)."""
    largest = summary["n"].max()

    def share_at(d, n):
        hit = d.loc[d["n"] == n, "share_of_oracle_edge"]
        return float(hit.iloc[0]) if len(hit) else np.nan

    out = []
    for (effect, model), d in summary[summary["model"] != "oracle"].groupby(["effect", "model"]):
        ok = d[d["share_of_oracle_edge"] >= target].sort_values("n")
        out.append({"effect": effect, "model": model,
                    "rows_needed": float(ok["n"].iloc[0]) if len(ok) else np.nan,
                    "share_at_2000": share_at(d, 2000), f"share_at_{largest}": share_at(d, largest)})
    return pd.DataFrame(out).set_index(["effect", "model"])


def fig_sample_size(summary: pd.DataFrame, name: str = "fig_sample_size") -> None:
    import matplotlib.pyplot as plt

    style = {"structured": (pl.VIOLET, "D", "-", "Structured (told the hypothesis)"),
             "logit": (pl.BLUE, "o", "-", "Logistic regression"), "hgb": (pl.ORANGE, "s", "--", "Gradient boosting"),
             "ridge": (pl.GREEN, "^", "-.", "Ridge"), "lasso": (pl.GREY, "v", ":", "Lasso"),
             "gp": (pl.INK, "x", "-", "Gaussian process")}
    from matplotlib.patches import Patch
    from ada.studies.stacking import training_bands      # imported here: stacking.py imports plotting.py

    bands = training_bands()                 # None until `python -m ada.studies.stacking --effective-only` has run
    nominal = bands["nominal"] if bands else (1300, 4200)
    band = bands["effective"] if bands else None
    effects = sorted(summary["effect"].unique())
    fig, axes = plt.subplots(1, len(effects), figsize=(2.9 * len(effects), 2.7), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, e in zip(axes, effects):
        d = summary[summary["effect"] == e]
        o = d[d["model"] == "oracle"].sort_values("n")
        ax.plot(o["n"], o["mean_auc"], color=pl.INK, lw=1, ls=":", label="Oracle (true probabilities)")
        for m, (color, marker, ls, label) in style.items():
            dd = d[d["model"] == m].sort_values("n")
            if len(dd):
                ax.errorbar(dd["n"], dd["mean_auc"], yerr=dd["sd_auc"] / np.sqrt(dd["worlds"]), color=color,
                            marker=marker, ls=ls, ms=3, lw=1.0, capsize=1.5, label=label)
        ax.axhline(0.5, color=pl.GREY, lw=0.8)
        ax.axvspan(nominal[0], nominal[1], color=pl.BLUE, alpha=0.07, lw=0)
        if band is not None:
            ax.axvspan(band[0], band[1], color=pl.INK, alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("Training rows", fontsize=7.5)
        ax.set_title(f"Planted effect: {e:g}x the size in the data", loc="left", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Out-of-sample AUC", fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Patch(color=pl.BLUE, alpha=0.15, lw=0))
    labels.append("Real study: rows")
    if band is not None:
        handles.append(Patch(color=pl.INK, alpha=0.2, lw=0))
        labels.append("Real study: effective windows")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6.5,
               columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.26, 1, 1))
    pl.save(fig, name)


def sample_size_report(sizes=SIZES, effects=EFFECTS, replicates=REPLICATES, n_jobs=-1) -> dict:
    worlds = run_study(sizes, effects, replicates, n_jobs)
    summary = summarise(worlds)
    needed = rows_needed(summary)
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    save_table(summary.set_index(["effect", "model", "n"]), "sample_size", "%.4f")
    needed.to_csv(cfg.TABLE_DIR / "sample_size_rows_needed.csv")
    worlds.to_csv(cfg.TABLE_DIR / "sample_size_worlds.csv", index=False)
    fig_sample_size(summary)
    return {"worlds": worlds, "summary": summary, "rows_needed": needed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="4 replicates, three sizes")
    args = parser.parse_args()
    res = sample_size_report(sizes=(1000, 4000, 16000) if args.quick else SIZES,
                             replicates=4 if args.quick else REPLICATES)
    pd.set_option("display.width", 160, "display.precision", 3)
    s = res["summary"]
    print(s.pivot_table(index=["effect", "model"], columns="n", values="mean_auc").round(3).to_string())
    print("\nShare of the oracle's edge captured, and rows needed to capture half of it:")
    print(res["rows_needed"].round(2).to_string())
    print("\nSaved results/tables/sample_size*.* and results/figures/fig_sample_size.*")


if __name__ == "__main__":
    main()
