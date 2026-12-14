"""
test_studies.py
===============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Automated checks of the studies that go beyond the main forecast comparison, of the report layer and of the
one-command runner, on FAKE data. Nothing here touches the real data.

  python tests/test_studies.py          # about 2 minutes

What is checked, in plain words
  INTERACTION    the crowding x weather cells match the project's two-way table; the cell is chosen on the
                 development years only; the hit-rate gap and the skip-the-cell strategy are computed correctly.
  STRUCTURED     the structured model cuts its cells from the training rows only; permutation importance is zero
                 for a group the model does not use and positive for one it does (prices, positioning, weather,
                 currencies).
  SIMULATIONS    the simulated world has every feature of the project and a planted effect only where intended;
                 the power analysis restores the real folders and finds a stronger effect easier.
  REPORT         AUC by group of commodities splits the original softs from the added assets; the results zip holds
                 the run time of every step.
  RUNNER         run.py lists stages that exist, and every module it starts can be imported; the three-soft and
                 NASA checks can be skipped.
  SUMMARY        the summary table adds the daily and regional rows only when those studies were run.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from ada import config as cfg  # noqa: E402
from ada.evaluate import diagnostics as dg  # noqa: E402
from ada.report import report  # noqa: E402
from ada.studies import interaction_check as ic  # noqa: E402
from ada.studies import power  # noqa: E402
from ada.studies import sample_size as ss  # noqa: E402
from ada.studies import structured as sm  # noqa: E402
from test_pipeline import use_workdir, world  # noqa: E402


# ---------------------------------------------------------------- interaction_check

def test_cells_match_the_two_way_table_of_the_project():
    ds = world("planted")[3]
    table = dg.two_way_table(ds, cfg.TEST_START)
    lab = ds[["y"]].join(ic.cell_labels(ds)).dropna(subset=["y"])
    lab = lab[lab.index.get_level_values("date") >= pd.Timestamp(cfg.TEST_START)]
    mine = lab.groupby(["crowding", "weather"]).size()
    assert (mine.reindex(table.index) == table["n"]).all()


def test_chosen_cell_uses_only_development_years():
    ds = world("planted")[3]
    cells = ic.cell_labels(ds)
    first = ic.choose_cell(ds, cells)
    changed = ds.copy()
    test_rows = changed.index.get_level_values("date") >= pd.Timestamp(cfg.TEST_START)
    changed.loc[test_rows, "y"] = 1.0 - changed.loc[test_rows, "y"]      # destroy the test-year outcomes
    assert ic.choose_cell(changed, cells) == first, "the rule must not depend on the test years"


def test_gap_is_negative_when_the_cell_really_is_worse():
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2019-01-04", periods=300, freq="W-FRI")
    idx = pd.MultiIndex.from_product([weeks, cfg.ASSETS], names=["date", "asset"])
    in_cell = rng.random(len(idx)) < 0.2
    y = np.where(in_cell, rng.random(len(idx)) < 0.30, rng.random(len(idx)) < 0.52).astype(float)
    d = pd.DataFrame({"y": y}, index=idx)
    gap = ic.hit_rate_gap(d, in_cell, draws=500)
    assert gap["estimate"] < -0.15 and gap["ci_high"] < 0 and gap["p_value"] < 0.05
    none = ic.hit_rate_gap(d.assign(y=(rng.random(len(idx)) < 0.5).astype(float)), in_cell, draws=500)
    assert none["ci_low"] < 0 < none["ci_high"] or none["p_value"] > 0.05


def test_skip_nothing_equals_plain_momentum_and_skipping_lowers_exposure():
    ds = world("planted")[3]
    base = ic.momentum_backtest(ds)
    none = ic.skip_cell_backtest(ds, pd.Series(False, index=ds.index))
    assert np.allclose(base["net"], none["net"])
    cells = ic.cell_labels(ds)
    skip = ic.skip_cell_backtest(ds, (cells["crowding"] == "low") & (cells["weather"] == "severe"))
    assert skip["exposure"].mean() < base["exposure"].mean()


# ---------------------------------------------------------------- structured

def test_structured_cell_cutoffs_come_from_the_training_rows_only():
    ds = world("planted")[3]
    train = ds[ds.index.get_level_values("date") < pd.Timestamp("2012-01-01")]
    test = ds[ds.index.get_level_values("date").year == 2012]
    a = sm.StructuredLogit().fit_predict(train, test, cfg.PRICE_FEATURES)
    changed = test.copy()
    changed["dir_crowd_z"] = changed["dir_crowd_z"] + 5.0               # shifts the test rows only
    b = sm.StructuredLogit().fit_predict(train, changed, cfg.PRICE_FEATURES)
    assert not np.allclose(a["score"], b["score"]), "cells of the test rows must follow their own values"
    shifted_train = train.copy()
    shifted_train["dir_crowd_z"] = shifted_train["dir_crowd_z"] + 5.0   # shifts the cut-offs
    c = sm.StructuredLogit().fit_predict(shifted_train, changed, cfg.PRICE_FEATURES)
    assert np.isfinite(c["score"]).all()
    assert a["score"].between(0, 1).all() and len(a) == len(test)


def test_permutation_importance_is_zero_for_an_unused_group_and_positive_for_a_used_one():
    rng = np.random.default_rng(1)
    n = 600
    sim, _ = ss.simulate(n, 2.0, rng)
    # a tiny labelled frame with the real column layout: y depends on a price feature only
    sim["y"] = (sim["dir_mom_4"] + 0.5 * rng.standard_normal(n) > 0).astype(float)
    sim["z_payoff"] = sim["dir_mom_4"]
    train, test = sim.iloc[:400], sim.iloc[400:].copy()
    big = sm._shuffled_copies(test, sm.GROUPS["logit"], 4, np.random.default_rng(2))
    assert len(big) == len(test) * (1 + 4 * len(sm.GROUPS["logit"]))
    from ada.forecast import models
    score = models.make_model("logit").fit_predict(train, big, cfg.FEATURE_SETS["PCWF"])["score"].to_numpy()
    n_te = len(test)
    y = test["y"].to_numpy()
    base = sm._auc(y, score[:n_te])
    drops = {}
    k = 1
    for _ in range(4):
        for g in sm.GROUPS["logit"]:
            drops.setdefault(g, []).append(base - sm._auc(y, score[k * n_te:(k + 1) * n_te]))
            k += 1
    assert np.mean(drops["prices"]) > 0.15
    assert abs(np.mean(drops["weather"])) < 0.05 and abs(np.mean(drops["currencies"])) < 0.05
    assert set(sm.GROUPS["logit"]) == {"prices", "positioning", "weather", "currencies", "weather in time"}


# ---------------------------------------------------------------- sample_size

def test_simulation_oracle_beats_chance_only_when_an_effect_is_planted():
    rng = np.random.default_rng(3)
    d, p = ss.simulate(40000, 1.0, rng)
    from sklearn.metrics import roc_auc_score
    assert 0.53 < roc_auc_score(d["y"], p) < 0.60
    assert abs(d["y"].mean() - 0.51) < 0.02
    d0, p0 = ss.simulate(40000, 0.0, rng)
    assert roc_auc_score(d0["y"], p0) < roc_auc_score(d["y"], p)
    assert set(cfg.FEATURE_SETS["PCWF"]).issubset(d.columns)


def test_the_structured_model_needs_fewer_rows_than_the_flexible_model_in_the_simulation():
    rows = ss.one_world(1000, 2.0, seed=5) + ss.one_world(1000, 2.0, seed=6)
    df = pd.DataFrame(rows).groupby("model")["auc"].mean()
    assert df["structured"] > df["hgb"] and df["oracle"] >= df["structured"] - 0.01


def test_rows_needed_picks_the_first_size_that_reaches_the_target_share():
    s = pd.DataFrame({
        "effect": [1.0] * 6, "model": ["oracle"] * 3 + ["logit"] * 3, "n": [1000, 4000, 16000] * 2,
        "mean_auc": [0.55] * 3 + [0.51, 0.53, 0.54], "sd_auc": 0.01, "worlds": 5, "oracle_auc": 0.55,
    })
    s["share_of_oracle_edge"] = (s["mean_auc"] - 0.5) / (s["oracle_auc"] - 0.5)
    need = ss.rows_needed(s)
    assert need.loc[(1.0, "logit"), "rows_needed"] == 4000


# ---------------------------------------------------------------- power

def test_power_one_world_runs_and_restores_the_real_paths():
    before = (cfg.WORK, cfg.RAW_DIR, cfg.RESULTS_DIR)
    row = power.one_world(strength=1.0, seed=123)
    assert (cfg.WORK, cfg.RAW_DIR, cfg.RESULTS_DIR) == before, "the real project folders must be restored"
    for key in ("auc_P", "auc_PCWF", "auc_gain", "ci_low", "detected", "momentum_hit_rate", "momentum_sharpe"):
        assert key in row and not (isinstance(row[key], float) and np.isnan(row[key])), key
    assert 0.3 < row["auc_P"] < 0.9 and 0.3 < row["auc_PCWF"] < 0.9
    assert np.isclose(row["auc_gain"], row["auc_PCWF"] - row["auc_P"], atol=1e-9)


def test_power_stronger_effect_gives_more_winning_momentum_trades():
    weak = np.mean([power.one_world(0.0, s)["momentum_hit_rate"] for s in (1, 2)])
    strong = np.mean([power.one_world(1.5, s)["momentum_hit_rate"] for s in (1, 2)])
    assert strong > weak + 0.03


def test_power_minimum_detectable_strength_picks_first_strength_above_target():
    summary = pd.DataFrame({"detection_rate": [0.05, 0.4, 0.85, 1.0]}, index=[0.0, 0.5, 1.0, 1.5])
    assert power.minimum_detectable_strength(summary).name == 1.0
    assert power.minimum_detectable_strength(summary.assign(detection_rate=0.1)) is None


# ---------------------------------------------------------------- report layer and runner

def test_auc_by_group_splits_the_original_softs_from_the_added_assets():
    tmp, panel, weather, ds = world("planted")
    idx = ds.index[ds.index.get_level_values("date") >= pd.Timestamp(cfg.TEST_START)]
    rng = np.random.default_rng(0)
    y = ds.loc[idx, "y"].to_numpy()
    pred = pd.DataFrame({"model": "ridge", "fset": "P", "score": y + rng.normal(0, 1.0, len(idx)), "conviction": 0.5}, index=idx)
    t = report.group_forecast_quality(ds, pred)
    assert set(t.index.get_level_values("group")) == {"original softs", "added assets"}
    assert (t["auc"] > 0.6).all() and t["n"].sum() == ds.loc[idx, "y"].notna().sum()
    assert (cfg.TABLE_DIR / "forecast_by_group_test.csv").exists()


def test_one_results_folder_holds_the_main_analysis_and_the_robustness_runs():
    tmp = Path(tempfile.mkdtemp(prefix="ada_layout_"))
    use_workdir(tmp)
    assert cfg.results_dir("main") == tmp / "results"
    assert cfg.results_dir("nasa") == tmp / "results" / "robustness" / "nasa"
    assert cfg.results_dir("softs3") == tmp / "results" / "robustness" / "softs3"


def test_forecasts_are_intermediate_data_and_live_next_to_the_prepared_tables_not_in_results():
    src = (ROOT / "src" / "ada").rglob("*.py")
    for path in src:
        text = path.read_text()
        assert 'RESULTS_DIR / "predictions' not in text, f"{path.name} writes forecasts into results/"


def test_run_py_lists_real_stages_and_every_module_it_starts_exists():
    out = subprocess.run([sys.executable, str(ROOT / "run.py"), "--list"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    modules = {line.split("python -m ")[1].split()[0] for line in out.stdout.splitlines() if "python -m" in line}
    assert {"ada.data.data_pull", "ada.report.report", "ada.studies.daily", "ada.report.paper_tables"} <= modules
    for m in modules:
        assert importlib.util.find_spec(m) is not None, m
    fast = subprocess.run([sys.executable, str(ROOT / "run.py"), "--list", "--fast", "--skip-download", "--skip-simulations"],
                          capture_output=True, text=True, cwd=ROOT).stdout
    assert "ada.data.data_pull" not in fast and "ada.studies.power" not in fast and "--quick" in fast
    bad = subprocess.run([sys.executable, str(ROOT / "run.py"), "--stage", "nonsense"], capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode != 0


def test_run_py_runs_the_three_soft_comparison_and_can_skip_the_robustness_checks():
    full = subprocess.run([sys.executable, str(ROOT / "run.py"), "--list"], capture_output=True, text=True, cwd=ROOT).stdout
    assert "'ADA_UNIVERSE': 'softs3'" in full and "'ADA_WEATHER_SOURCE': 'nasa'" in full
    lean = subprocess.run([sys.executable, str(ROOT / "run.py"), "--list", "--skip-robustness"], capture_output=True,
                          text=True, cwd=ROOT).stdout
    assert "softs3" not in lean and "nasa" not in lean and "ada.report.paper_tables" in lean


def test_summary_table_adds_the_daily_and_regional_rows_only_when_their_results_exist():
    from ada.report import paper_tables as pt
    assert pt._span(16000, 16000) == "16,000" and pt._span(2792.4, 8631.6) == "2,792--8,632"
    daily = pd.DataFrame({"model": ["logit"], "comparison": ["PCWF minus P"], "auc_diff": [0.004], "ci_low": [0.001],
                          "ci_high": [0.008], "p_holm_primary": [0.20]})
    daily_sharpe = pd.DataFrame({"comparison": ["headline minus plain momentum"], "estimate": [0.30], "ci_low": [-0.28], "ci_high": [0.84]})
    regions = pd.DataFrame({"significant_after_holm_5pct": [0], "tests_all_years": [60], "significant_unadjusted_5pct": [3],
                            "expected_false_positives_unadjusted": [3.6]})
    original = pt.read
    try:
        pt.read = lambda name: {"daily_auc_difference_tests_test": daily, "daily_sharpe_tests_test": daily_sharpe,
                                "regions_replication": regions}[name]
        rows = pt._optional_rows()
        assert len(rows) == 3 and "Not supported" in rows[0] and "D2" in rows[1] and "Not supported" in rows[1]
        assert "0 of 60" in rows[2] and "3.6 are expected" in rows[2]
        daily_sharpe["ci_low"] = 0.05                          # the interval of D2 above zero: supported
        assert "Supported" in pt._optional_rows()[1] and "Not supported" not in pt._optional_rows()[1]
        daily["p_holm_primary"] = 0.01                         # interval above zero AND Holm p below 5%: now supported
        assert "Supported" in pt._optional_rows()[0] and "Not supported" not in pt._optional_rows()[0]

        def missing(name):
            raise FileNotFoundError(name)
        pt.read = missing
        assert pt._optional_rows() == []                       # nothing is faked when a study was not run
    finally:
        pt.read = original


# ---------------------------------------------------------------------------

def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:                                    # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - len(failed)} of {len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
