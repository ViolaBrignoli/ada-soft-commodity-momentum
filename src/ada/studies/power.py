"""
power.py
========

Stage 5 (supplementary, fake data): a POWER ANALYSIS of the main test.

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

WHY. If adding positioning, weather and currencies to prices does not improve out-of-sample forecasts of
momentum trades, that can mean two very different things:
  (a) there is no such effect, or
  (b) there may be one, but a study of this size (a few thousand training rows, eight test years) could not
      have found it.
A power analysis tells which of the two the data can speak to.

HOW. Fake worlds (synthetic.py) are generated in which an effect of known
size is planted: momentum reverses when speculators are crowded in the trend's
direction, and weather shocks strengthen or weaken the trend. The effect is
scaled by a "strength" from 0 (nothing to find) upwards. In every fake world
the SAME pipeline as for the real data is run (cleaning, features, purged
walk-forward on the test years, logistic regression) and the SAME pre-registered
test is applied: is the AUC of prices + positioning + weather (PCWF) higher than
the AUC of prices only (P), with a 95% block-bootstrap interval above zero?

READING THE RESULT
  * strength 0      the share of "detections" is the false-positive rate of the
                    test; it should be close to 5% (or below).
  * larger strength the share of detections is the power. The smallest average
                    AUC gain that is detected in at least 80% of the fake worlds
                    is the minimum detectable effect.
Then compare with what was observed on the real data (a gain of about 0 or
slightly negative): if the real gain is far below the minimum detectable effect,
the data cannot rule out a modest real effect; they can only rule out a large one.

LIMITS. The planted effect is one specific design of an effect (a crowding
reversal plus a weather amplifier), not the only possible one. Fake worlds
copy the sample size and calendar of the real study, not its exact noise.

Run:   python -m ada.studies.power            # about 7 minutes on 2 cores; uses all CPU cores
       python -m ada.studies.power --quick    # 4 replicates per strength, a few minutes
Outputs: results/tables/power_analysis.csv/.tex and results/figures/fig_power.*
"""

import argparse
import contextlib
import io
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ada.data import cleaning
from ada import config as cfg
from ada.evaluate import evaluation as ev
from ada.prep import features
from ada.report import plotting as pl
from ada.evaluate import strategies as st
from ada.data import synthetic
from ada.forecast import walkforward
from ada.report.report import save_table

STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)    # 0 = nothing planted, 1 = the default fake world
REPLICATES = 40                                  # fake worlds per strength
AUC_DRAWS = 300                                  # bootstrap draws inside each fake world
MODEL = "logit"                                  # the model used for the test (as in the main analysis)
SEED_BASE = 10_000                               # fake worlds use seeds SEED_BASE + 1, 2, ...
TARGET_POWER = 0.80


@contextmanager
def workdir(path):
    """Temporarily point the whole pipeline at another folder, then restore the real one."""
    names = ["WORK", "RAW_DIR", "PROCESSED_DIR", "RESULTS_DIR", "FIG_DIR", "TABLE_DIR"]
    old = {n: getattr(cfg, n) for n in names}
    path = Path(path)
    cfg.WORK = path
    cfg.RAW_DIR = path / "data" / "raw"
    cfg.PROCESSED_DIR = path / "data" / "processed"
    cfg.RESULTS_DIR = path / "results"
    cfg.FIG_DIR = cfg.RESULTS_DIR / "figures"
    cfg.TABLE_DIR = cfg.RESULTS_DIR / "tables"
    try:
        yield
    finally:
        for n, v in old.items():
            setattr(cfg, n, v)


def one_world(strength: float, seed: int) -> dict:
    """Build one fake world, run the pipeline and the pre-registered test, return the summary."""
    with tempfile.TemporaryDirectory(prefix="ada_power_") as tmp, workdir(tmp):
        synthetic.make_raw_data(tmp, "planted", seed=seed, strength=strength)
        with contextlib.redirect_stdout(io.StringIO()):
            cleaning.build_panel()
            ds = features.build_dataset()
        pred = walkforward.run([MODEL], ["P", "PCWF"], cfg.TEST_YEARS, ds, verbose=False)
        clf = ev.classification_table(pred, ds, start=cfg.TEST_START)
        test = ev.bootstrap_auc_diff(pred, ds, MODEL, "PCWF", "P", start=cfg.TEST_START, draws=AUC_DRAWS, seed=seed)
        momentum = st.all_strategies(ds, pred.iloc[:0].assign(model=MODEL, fset="P"))["momentum"]
        return {
            "strength": strength, "seed": seed,
            "auc_P": clf.loc[(MODEL, "P"), "auc"], "auc_PCWF": clf.loc[(MODEL, "PCWF"), "auc"],
            "auc_gain": test["auc_diff"], "ci_low": test["ci_low"],
            "detected": bool(test["ci_low"] > 0),
            "momentum_hit_rate": clf.loc[(MODEL, "P"), "base_rate"],
            "momentum_sharpe": ev.sharpe(momentum.loc[cfg.TEST_START:, "net"]),
        }


def run_power(strengths=STRENGTHS, replicates=REPLICATES, n_jobs=-1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (one row per fake world, one row per strength)."""
    jobs = [(s, SEED_BASE + 1000 * i + r + 1) for i, s in enumerate(strengths) for r in range(replicates)]
    rows = Parallel(n_jobs=n_jobs)(delayed(one_world)(s, seed) for s, seed in jobs)
    worlds = pd.DataFrame(rows)
    summary = worlds.groupby("strength").agg(
        worlds=("detected", "size"),
        detection_rate=("detected", "mean"),
        mean_auc_P=("auc_P", "mean"),
        mean_auc_PCWF=("auc_PCWF", "mean"),
        mean_auc_gain=("auc_gain", "mean"),
        momentum_hit_rate=("momentum_hit_rate", "mean"),
        momentum_sharpe=("momentum_sharpe", "mean"),
    )
    return worlds, summary


def minimum_detectable_strength(summary: pd.DataFrame, target: float = TARGET_POWER) -> pd.Series | None:
    """The weakest planted effect (first strength on the grid) detected in at least `target` of the fake worlds."""
    strong = summary[summary["detection_rate"] >= target]
    return None if strong.empty else strong.iloc[0].rename(strong.index[0])


def real_data_anchor() -> dict:
    """What was observed on the real data (test years, logit), if the main analysis has been run."""
    out = {}
    auc = cfg.TABLE_DIR / "auc_difference_tests_test.csv"
    if auc.exists():
        t = pd.read_csv(auc)
        row = t[(t["model"] == MODEL) & (t["comparison"] == "PCWF minus P")]
        if len(row):
            out["auc_gain_real"] = float(row["auc_diff"].iloc[0])
            out["auc_gain_real_ci"] = (float(row["ci_low"].iloc[0]), float(row["ci_high"].iloc[0]))
    clf = cfg.TABLE_DIR / "forecast_quality_test.csv"
    if clf.exists():
        t = pd.read_csv(clf)
        out["momentum_hit_rate_real"] = float(t["base_rate"].iloc[0])
    return out


def fig_power(summary: pd.DataFrame, name: str = "fig_power") -> None:
    """Share of fake worlds in which the test detects the planted effect, by strength of the effect."""
    import matplotlib.pyplot as plt

    s = summary.sort_index()
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    x = np.arange(len(s))
    ax.plot(x, 100 * s["detection_rate"], color=pl.BLUE, marker="o", ms=4, label="Share of fake worlds where the test detects the effect")
    ax.axhline(100 * TARGET_POWER, color=pl.INK, lw=0.8, ls=":", label="80% power (conventional target)")
    ax.axhline(5, color=pl.GREY, lw=0.8, ls="--", label="5% (false-positive rate if the test were calibrated)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:g}\n({100 * h:.0f}% wins)" for k, h in zip(s.index, s["momentum_hit_rate"])], fontsize=7)
    ax.set_xlabel("Strength of the planted effect (share of momentum trades that win in that fake world)", fontsize=8)
    ax.set_ylabel("Fake worlds where the test detects it, %")
    ax.set_ylim(-3, 103)
    ax.set_title("What could this study detect? Power of the pre-registered test", loc="left")
    # reference lines are explained in a legend below the plot, so no text sits on the lines
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1, fontsize=7.5)
    fig.tight_layout()
    pl.save(fig, name)


def power_report(strengths=STRENGTHS, replicates=REPLICATES, n_jobs=-1) -> dict:
    worlds, summary = run_power(strengths, replicates, n_jobs)
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    save_table(summary, "power_analysis", "%.3f")
    worlds.to_csv(cfg.TABLE_DIR / "power_analysis_worlds.csv", index=False)
    fig_power(summary)
    return {"worlds": worlds, "summary": summary,
            "minimum_detectable": minimum_detectable_strength(summary), "real": real_data_anchor()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="4 fake worlds per strength")
    args = parser.parse_args()
    out = power_report(replicates=4 if args.quick else REPLICATES)
    print(out["summary"].round(3).to_string())
    md = out["minimum_detectable"]
    print("\nWeakest planted effect detected in at least 80% of fake worlds:",
          "none on this grid" if md is None else f"strength {md.name:g} (AUC gain {md['mean_auc_gain']:.3f}, "
          f"momentum wins {100 * md['momentum_hit_rate']:.0f}%, momentum Sharpe {md['momentum_sharpe']:.2f})")
    print("Observed on the real data:", out["real"] or "main analysis not run yet")
    print("Saved results/tables/power_analysis.* and results/figures/fig_power.*")


if __name__ == "__main__":
    main()
