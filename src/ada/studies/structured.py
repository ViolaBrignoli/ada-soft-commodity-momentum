"""
structured.py
=============

Stage 5 (exploratory): a model built around the hypothesis, and what the models actually use.

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

WHY. The six models of the main analysis are flexible: with all the features of PCWF
they can in principle find ANY pattern, but 3,000 noisy training rows are too few to
learn a pattern they are not told about (see sample_size.py). The research question,
however, names a specific pattern: whether momentum survives depends on speculative
crowding AND on weather shocks TOGETHER. This script builds the smallest model that
is given exactly that hypothesis, and asks two questions.

 1. Does telling the model the hypothesis help? A logistic regression on prices plus
    the nine crowding x weather cells (feature set "PS", structured) is compared out
    of sample with the same regression on prices only (P) and on all PCWF features
    (PCWF), with block-bootstrap intervals for the AUC differences.
    The cells of every year are cut with terciles of the TRAINING rows only.

 2. What do the models use, and is it stable? Permutation importance, by group of
    features: after the model is fitted on the past, the values of one group are
    shuffled in the test year; the drop in AUC says how much the model relied on that
    group. Done year by year for the logistic regression (PCWF), the gradient-boosting
    model (PCWF) and the structured model. A group that matters in only one year, or
    not at all, is not a dependable source of forecasts.

STATUS. Exploratory (the test years were already looked at in the main analysis):
reported next to the two pre-registered tests, not instead of them. Only the logistic
regression and gradient boosting are used, because their fit can be done once and
applied to many shuffled copies of the test year; the other models are slower.

Run:   PYTHONPATH=src python -m ada.studies.structured
Needs: data/processed/dataset.csv (stage 2)
Writes: results/tables/structured_auc.*, structured_auc_tests.*, importance_by_year.csv,
        importance_summary.*, results/figures/fig_structured.*, fig_importance.*
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score

from ada import config as cfg
from ada.evaluate import diagnostics as dg
from ada.evaluate import evaluation as ev
from ada.prep import features
from ada.forecast import models
from ada.report import plotting as pl
from ada.forecast import validation
from ada.report.report import save_table

CELLS = 3                                   # terciles of crowding and of weather shock
CELL_COLUMNS = ["dir_crowd_z", "precip_z_13", "temp_z_13"]   # what the cells are made from
YEARS = cfg.DEV_YEARS + cfg.TEST_YEARS
REPEATS = 10                                # shuffles per group and year for the importance
SEED = cfg.SEED


# ---------------------------------------------------------------------------
# The structured model
# ---------------------------------------------------------------------------

def cell_design(frame: pd.DataFrame, cuts_c: np.ndarray, cuts_s: np.ndarray) -> np.ndarray:
    """One-hot encoding of the 3 x 3 crowding x weather-shock cells of every row."""
    shock = dg.regime_inputs(frame)["weather_shock"].to_numpy()
    ci = np.searchsorted(cuts_c, frame["dir_crowd_z"].to_numpy())
    si = np.searchsorted(cuts_s, shock)
    code = ci * CELLS + si
    return (code[:, None] == np.arange(CELLS * CELLS)[None, :]).astype(float)


class StructuredLogit(models.Model):
    """
    L2-penalised logistic regression of "the momentum trade profits" on the price features
    plus the nine crowding x weather cells. The cell cut-offs come from the training rows only.
    `feats` are the price features; the cells are added here.
    """
    name, kind = "logit", "clf"

    def fit_predict(self, train, test, feats, context=None):
        shock_tr = dg.regime_inputs(train)["weather_shock"].to_numpy()
        cuts_c = np.nanquantile(train["dir_crowd_z"], [1 / 3, 2 / 3])
        cuts_s = np.nanquantile(shock_tr, [1 / 3, 2 / 3])
        x_tr = np.hstack([train[feats].to_numpy(), cell_design(train, cuts_c, cuts_s)])
        x_te = np.hstack([test[feats].to_numpy(), cell_design(test, cuts_c, cuts_s)])
        x_tr, x_te = models.standardise(pd.DataFrame(x_tr), pd.DataFrame(x_te))
        y = train["y"].astype(int).to_numpy()
        model = LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=models.inner_cv(),
                                     scoring="neg_log_loss", max_iter=2000).fit(x_tr, y)
        p = model.predict_proba(x_te)[:, 1]
        return models._output(test.index, p, 2 * p - 1)


def run_structured(ds: pd.DataFrame, years=YEARS) -> pd.DataFrame:
    """Walk-forward predictions of the structured model, labelled model "logit", feature set "PS"."""
    out = []
    for year, train_pos, test_pos in validation.purged_expanding_splits(ds, years):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fold = StructuredLogit().fit_predict(ds.iloc[train_pos], ds.iloc[test_pos], cfg.PRICE_FEATURES)
        fold["model"], fold["fset"], fold["fold"] = "logit", "PS", year
        out.append(fold)
    return pd.concat(out)


# ---------------------------------------------------------------------------
# Question 1: does the hypothesis help?
# ---------------------------------------------------------------------------

def auc_comparison(ds: pd.DataFrame, draws: int = cfg.AUC_BOOTSTRAP_DRAWS) -> dict:
    from ada.forecast import walkforward

    base = walkforward.run(["logit"], ["P", "PCWF"], YEARS, ds, verbose=False)
    pred = pd.concat([base, run_structured(ds)])
    windows = {"development": (f"{cfg.DEV_YEARS[0]}-01-01", f"{cfg.DEV_YEARS[-1]}-12-31"),
               "test": (cfg.TEST_START, None)}
    levels, tests = [], []
    for period, (a, b) in windows.items():
        clf = ev.classification_table(pred, ds, a, b).reset_index()
        clf["period"] = period
        levels.append(clf)
        for fa, fb in (("PS", "P"), ("PS", "PCWF"), ("PCWF", "P")):
            t = ev.bootstrap_auc_diff(pred, ds, "logit", fa, fb, start=a, end=b, draws=draws)
            tests.append({"period": period, **t})
    return {"pred": pred, "levels": pd.concat(levels).set_index(["period", "fset"]),
            "tests": pd.DataFrame(tests).drop(columns="model")}


# ---------------------------------------------------------------------------
# Question 2: what do the models use?
# ---------------------------------------------------------------------------

_SIGNAL_GROUPS = {"prices": cfg.PRICE_FEATURES, "positioning": cfg.CROWD_FEATURES, "weather": cfg.WEATHER_FEATURES,
                  "weather in time": cfg.TIME_FEATURES, "currencies": cfg.CURRENCY_FEATURES}
GROUPS = {"logit": dict(_SIGNAL_GROUPS), "hgb": dict(_SIGNAL_GROUPS)}
STRUCTURED_GROUPS = {"prices": cfg.PRICE_FEATURES, "crowding x weather": CELL_COLUMNS}


def _shuffled_copies(test: pd.DataFrame, groups: dict, repeats: int, rng: np.random.Generator) -> pd.DataFrame:
    """The test year once clean, then `repeats` copies per group with that group's rows shuffled together."""
    frames = [test]
    for _ in range(repeats):
        for cols in groups.values():
            c = test.copy()
            c[cols] = test[cols].to_numpy()[rng.permutation(len(test))]
            frames.append(c)
    return pd.concat(frames)


def _auc(y, score):
    return roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan


def permutation_importance(ds: pd.DataFrame, model_name: str, years=YEARS, repeats: int = REPEATS,
                           seed: int = SEED) -> pd.DataFrame:
    """
    Per test year and feature group: AUC of the clean test year minus the mean AUC over shuffled copies.
    The model is fitted once per year, on the purged past, and predicts the clean and all shuffled
    copies in one call.
    """
    structured = model_name == "structured"
    groups = STRUCTURED_GROUPS if structured else GROUPS[model_name]
    feats = cfg.PRICE_FEATURES if structured else cfg.FEATURE_SETS[cfg.SAMPLE_SET]     # every signal group, weather in time included
    rng = np.random.default_rng(seed)
    rows = []
    for year, train_pos, test_pos in validation.purged_expanding_splits(ds, years):
        train, test = ds.iloc[train_pos], ds.iloc[test_pos]
        big = _shuffled_copies(test, groups, repeats, rng)
        model = StructuredLogit() if structured else models.make_model(model_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score = model.fit_predict(train, big, feats, context=ds)["score"].to_numpy()
        n = len(test)
        y = test["y"].to_numpy()
        ok = ~np.isnan(y)
        base = _auc(y[ok], score[:n][ok])
        perm = {g: [] for g in groups}
        k = 1
        for _ in range(repeats):
            for g in groups:
                perm[g].append(_auc(y[ok], score[k * n:(k + 1) * n][ok]))
                k += 1
        for g in groups:
            rows.append({"model": model_name, "year": year, "group": g, "auc": base,
                         "importance": base - float(np.nanmean(perm[g]))})
    return pd.DataFrame(rows)


def importance_summary(imp: pd.DataFrame) -> pd.DataFrame:
    g = imp.groupby(["model", "group"])
    out = pd.DataFrame({
        "mean_auc_drop": g["importance"].mean(),
        "share_of_years_positive": g["importance"].apply(lambda x: float((x > 0).mean())),
        "mean_auc_drop_development": imp[imp["year"].isin(cfg.DEV_YEARS)].groupby(["model", "group"])["importance"].mean(),
        "mean_auc_drop_test": imp[imp["year"].isin(cfg.TEST_YEARS)].groupby(["model", "group"])["importance"].mean(),
        "years": g["importance"].size(),
    })
    return out


# ---------------------------------------------------------------------------
# Figures and report
# ---------------------------------------------------------------------------

def fig_structured(tests: pd.DataFrame, name: str = "fig_structured") -> None:
    import matplotlib.pyplot as plt

    labels = {"PS minus P": "Hypothesis cells + prices\nminus prices only",
              "PS minus PCWF": "Hypothesis cells + prices\nminus all PCWF features",
              "PCWF minus P": "All features\nminus prices only"}
    order = ["PS minus P", "PS minus PCWF", "PCWF minus P"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for j, (period, color, marker, dy) in enumerate((("development", pl.BLUE, "o", -0.12),
                                                     ("test", pl.ORANGE, "s", 0.12))):
        d = tests[tests["period"] == period].set_index("comparison").reindex(order)
        y = np.arange(len(order)) + dy
        est = d["auc_diff"].to_numpy()
        ax.errorbar(est, y, xerr=[est - d["ci_low"].to_numpy(), d["ci_high"].to_numpy() - est],
                    fmt=marker, color=color, ms=5, lw=1, capsize=2.5,
                    label="Development 2012-2018" if period == "development" else "Test 2019-2026")
    ax.axvline(0, color=pl.INK, lw=0.8)
    ax.set_yticks(range(len(order)), [labels[k] for k in order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in out-of-sample AUC (logistic regression; bars: 95% block-bootstrap interval)")
    ax.set_title("Does telling the model the hypothesis help?", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    pl.save(fig, name)


def fig_importance(imp: pd.DataFrame, name: str = "fig_importance") -> None:
    import matplotlib.pyplot as plt

    titles = {"logit": "Logistic regression, all features", "hgb": "Gradient boosting, all features",
              "structured": "Structured model (prices + cells)"}
    styles = {"prices": (pl.BLUE, "o", "-"), "positioning": (pl.ORANGE, "s", "--"),
              "weather": (pl.GREEN, "^", "-."), "weather in time": ("#00a3c4", "P", "--"),
              "currencies": ("#b8312f", "v", ":"), "crowding x weather": (pl.VIOLET, "D", "-")}
    names = [m for m in ("logit", "hgb", "structured") if m in imp["model"].unique()]
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, names):
        d = imp[imp["model"] == m]
        for g, dd in d.groupby("group"):
            color, marker, ls = styles[g]
            ax.plot(dd["year"], dd["importance"], color=color, marker=marker, ls=ls, ms=3.5, lw=1.1, label=g)
        ax.axhline(0, color=pl.INK, lw=0.8)
        ax.axvline(cfg.TEST_YEARS[0] - 0.5, color=pl.GREY, lw=0.8, ls=":")
        ax.set_title(titles[m], loc="left", fontsize=8.5)
        ax.set_xlabel("Test year")
        ax.set_xticks(range(YEARS[0], YEARS[-1] + 1, 2))
        # one legend per panel BELOW the axes (inside it would sit on the lines)
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2,
                  columnspacing=1.0, handletextpad=0.4)
    axes[0].set_ylabel("AUC lost when the group is shuffled")
    fig.tight_layout()
    pl.save(fig, name)


def structured_report(ds: pd.DataFrame | None = None, repeats: int = REPEATS) -> dict:
    ds = features.load_dataset() if ds is None else ds
    cmp_ = auc_comparison(ds)
    imp = pd.concat([permutation_importance(ds, m, repeats=repeats) for m in ("logit", "hgb", "structured")],
                    ignore_index=True)
    summary = importance_summary(imp)
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    save_table(cmp_["levels"][["n", "base_rate", "auc"]], "structured_auc", "%.3f")
    save_table(cmp_["tests"].set_index(["period", "comparison"]), "structured_auc_tests", "%.3f")
    imp.to_csv(cfg.TABLE_DIR / "importance_by_year.csv", index=False)
    save_table(summary, "importance_summary", "%.4f")
    fig_structured(cmp_["tests"])
    fig_importance(imp)
    return {**cmp_, "importance": imp, "importance_summary": summary}


def main() -> None:
    res = structured_report()
    pd.set_option("display.width", 170, "display.precision", 3)
    print("\nOut-of-sample AUC (logistic regression):")
    print(res["levels"][["n", "base_rate", "auc"]].round(3).to_string())
    print("\nDifferences, with 95% block-bootstrap intervals:")
    print(res["tests"].round(3).to_string(index=False))
    print("\nPermutation importance (AUC lost when a group is shuffled):")
    print(res["importance_summary"].round(4).to_string())
    print("\nSaved results/tables/structured_*.*, importance_*.* and results/figures/fig_structured.*, fig_importance.*")


if __name__ == "__main__":
    main()
