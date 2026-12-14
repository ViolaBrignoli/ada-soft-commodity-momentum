"""
test_stacking.py
================

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Automated checks of the weather window totals, the stacked-signals regime, the effective sample size and the
statistics, on FAKE data.

  python tests/test_stacking.py          # about 1-2 minutes

What is checked, in plain words
  RAIN WINDOWS     a region with an exactly dry season: a weekly z-score is 0 / 0 there and loses the window, the
                   window totals used by the project keep every window, finite and bounded, and never look at
                   the future.
  STACKED DATA     its 52-week rows are exactly the rows of dataset.csv; the side of each row follows its own
                   lookback; every row needs the same features.
  STACKED TRAINING the models score only the 52-week trades of the test year, with the same index as the primary
                   regime; training labels never reach into the test year; scrambling the future changes nothing;
                   the LSTM runs on the stacked sequences (only if PyTorch is installed).
  EFFECTIVE SIZE   average uniqueness is 1/4 for weekly rows with 4-week labels, 1/12 when three trades are stacked,
                   and the effective number of observations does not grow with stacking.
  STATISTICS       Holm adjustment; the paired AUC bootstrap is centred on the observed gap.
  HISTORY          the weather history starts early enough for the first anomaly to exist when the prices start.
"""

import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from ada import config as cfg  # noqa: E402
from ada.evaluate import evaluation as ev  # noqa: E402
from ada.prep import features  # noqa: E402
from ada.forecast import models  # noqa: E402
from ada.studies import stacking  # noqa: E402
from ada.forecast import validation  # noqa: E402
from ada.forecast import walkforward  # noqa: E402
from test_pipeline import quietly, use_workdir, world  # noqa: E402


def stacked_world(variant="planted"):
    """The cached synthetic world of test_pipeline.py plus its stacked dataset."""
    tmp, panel, weather, ds = world(variant)
    key = ("stacked", variant)
    if key not in _CACHE:
        _CACHE[key] = quietly(features.build_stacked_dataset)
    use_workdir(tmp)
    return tmp, weather, ds, _CACHE[key]


_CACHE = {}


# ---------------------------------------------------------------------------
# The rain fix
# ---------------------------------------------------------------------------

def dry_season_weather(years=12, seed=0):
    """One region, weekly, with exactly zero rain from week 20 to 40 in every year except the last."""
    fridays = pd.date_range("2000-01-07", periods=52 * years, freq="W-FRI")
    rng = np.random.default_rng(seed)
    woy = fridays.isocalendar().week.to_numpy().astype(int)
    rain = rng.gamma(2.0, 8.0, size=len(fridays))
    dry = (woy >= 20) & (woy <= 40)
    rain[dry] = 0.0
    last_year = fridays.year == fridays.year.max()
    rain[dry & last_year & (woy == 30)] = 6.0                  # a single drizzle after twelve bone-dry years
    return pd.DataFrame({"date": fridays, "region": "dry_region", "commodity": "sugar", "precip_mm": rain,
                         "temp_mean": 25 + rng.normal(size=len(fridays)), "water_mm": rain - 4.0,
                         "frost_days": 0.0, "heat_days": 0.0}), dry


def test_window_totals_keep_dry_season_windows_where_weekly_z_scores_are_undefined():
    weather, dry = dry_season_weather()
    naive = features.region_anomalies(weather)                       # weekly z-scores: 0 / 0 when every earlier year was dry
    fixed = features.commodity_weather(weather)
    start = weather["date"].min() + pd.DateOffset(years=cfg.WEATHER_MIN_YEARS + 1)
    late_naive = naive[naive["date"] >= start]
    late_f = fixed[fixed["date"] >= start]
    assert late_naive["precip_z"].isna().sum() > 50, "sanity: a weekly z-score loses the dry-season weeks"
    assert late_f[["precip_z_4", "precip_z_13"]].notna().all().all(), "the window totals keep every window"
    assert np.isfinite(late_f[["precip_z_4", "precip_z_13"]].to_numpy()).all()
    assert late_f[["precip_z_4", "precip_z_13"]].abs().to_numpy().max() <= cfg.ANOMALY_CLIP + 1e-12
    # an all-zero window in a dry-season year with nothing unusual is exactly "normal"
    quiet = late_f[(late_f["date"].dt.year == weather["date"].dt.year.max() - 2)
                   & (late_f["date"].dt.isocalendar().week.between(25, 40))]
    assert (quiet["precip_z_4"].abs() < 1e-9).all()
    # the drizzle after twelve dry years is a large anomaly, but a finite one
    drizzle = late_f[late_f["date"].dt.year == weather["date"].dt.year.max()]["precip_z_4"].max()
    assert 2.0 < drizzle <= cfg.ANOMALY_CLIP + 1e-12


def test_window_totals_do_not_look_ahead():
    weather, _ = dry_season_weather(years=14)
    cutoff = pd.Timestamp("2009-06-26")
    scrambled = weather.copy()
    after = scrambled["date"] > cutoff
    rng = np.random.default_rng(1)
    scrambled.loc[after, "precip_mm"] = rng.permutation(scrambled.loc[after, "precip_mm"].to_numpy()) * 4
    a, b = features.commodity_weather(weather), features.commodity_weather(scrambled)
    cols = ["precip_z_4", "precip_z_13"]
    pd.testing.assert_frame_equal(a[a["date"] <= cutoff][cols].reset_index(drop=True),
                                  b[b["date"] <= cutoff][cols].reset_index(drop=True))
    assert not a[a["date"] > cutoff + pd.Timedelta(weeks=20)][cols].equals(
        b[b["date"] > cutoff + pd.Timedelta(weeks=20)][cols]), "sanity: the scrambling must change later windows"


# ---------------------------------------------------------------------------
# Stacked dataset
# ---------------------------------------------------------------------------

def test_stacked_primary_rows_equal_the_dataset():
    _, _, ds, st = stacked_world()
    primary = st[st["signal"] == cfg.PRIMARY_LOOKBACK].reset_index()
    primary = primary.drop(columns="asset").rename(columns={"base_asset": "asset"}).set_index(["date", "asset"]).sort_index()
    assert primary.index.equals(ds.index)
    shared = [c for c in ds.columns if c in primary.columns and ds[c].dtype.kind == "f"]
    pd.testing.assert_frame_equal(primary[shared], ds[shared], check_exact=False, rtol=1e-12, atol=1e-12)


def test_stacked_side_follows_its_own_lookback():
    _, _, _, st = stacked_world()
    for lookback in cfg.STACK_LOOKBACKS:
        part = st[st["signal"] == lookback]
        assert (part["side"] == np.sign(part[f"mom_{lookback}"])).all()
        assert np.allclose(part["lookback_yrs"], lookback / cfg.WEEKS_PER_YEAR)
    d = st[st["signal"] == 13]["dir_crowd_z"] - st[st["signal"] == 13]["side"] * st[st["signal"] == 13]["crowd_z"]
    assert d.abs().max() < 1e-12
    assert st[cfg.FEATURE_SETS["PCWF"]].notna().all().all()
    assert set(st["base_asset"]) == set(cfg.ASSETS)
    # the asset level is one series per (commodity, lookback)
    assert set(st.index.get_level_values("asset")) == {f"{a}|{l}" for a in cfg.ASSETS for l in cfg.STACK_LOOKBACKS}


def test_stacked_labels_share_the_return_path():
    """Same Friday, same commodity: the 4-week return is identical, only the side (and so y) may differ."""
    _, _, _, st = stacked_world()
    d = st.reset_index().pivot_table(index=["date", "base_asset"], columns="signal", values="ret_next")
    assert np.allclose(d[13], d[52], equal_nan=True) and np.allclose(d[26], d[52], equal_nan=True)
    t1 = st.reset_index().pivot_table(index=["date", "base_asset"], columns="signal", values="t1", aggfunc="first")
    assert (t1[13] == t1[52]).all()


# ---------------------------------------------------------------------------
# Stacked training and scoring
# ---------------------------------------------------------------------------

def test_stacked_walkforward_scores_only_primary_rows():
    _, _, ds, st = stacked_world()
    year = 2016
    out = walkforward.run(["ridge", "logit"], ["PCWF"], [year], st, verbose=False,
                          score_signal=cfg.PRIMARY_LOOKBACK, extra_features=cfg.STACK_EXTRA_FEATURES)
    expected = ds[ds.index.get_level_values("date").year == year].index
    for model in ("ridge", "logit"):
        got = out[out["model"] == model].index
        assert got.names == ["date", "asset"]
        assert got.sort_values().equals(expected.sort_values()), "the stacked regime must score the same trades"
        assert set(got.get_level_values("asset")) <= set(cfg.ASSETS)


def test_stacked_splits_never_leak_the_test_year():
    _, _, _, st = stacked_world()
    t1 = pd.to_datetime(st["t1"]).to_numpy()
    for year, train, test in validation.purged_expanding_splits(st, cfg.DEV_YEARS + cfg.TEST_YEARS):
        assert t1[train].max() < np.datetime64(f"{year}-01-01")
        assert set(train).isdisjoint(test)


def test_stacked_forecasts_ignore_the_future():
    _, _, _, st = stacked_world()
    year = 2016
    scrambled = st.copy()
    rng = np.random.default_rng(2)
    dates = scrambled.index.get_level_values("date")
    from_year = pd.to_datetime(scrambled["t1"]).to_numpy() >= np.datetime64(f"{year}-01-01")
    for col in ["y", "z_payoff", "ret_next"]:
        scrambled.loc[from_year, col] = rng.permutation(scrambled.loc[from_year, col].to_numpy())
    after = dates >= pd.Timestamp(f"{year + 1}-01-01")
    for col in cfg.FEATURE_SETS["PCWF"] + cfg.STACK_EXTRA_FEATURES:
        scrambled.loc[after, col] = rng.permutation(scrambled.loc[after, col].to_numpy())
    kwargs = dict(verbose=False, score_signal=cfg.PRIMARY_LOOKBACK, extra_features=cfg.STACK_EXTRA_FEATURES)
    for name in ("ridge", "logit"):
        a = walkforward.run([name], ["PCWF"], [year], st, **kwargs)
        b = walkforward.run([name], ["PCWF"], [year], scrambled, **kwargs)
        pd.testing.assert_series_equal(a["score"], b["score"], check_exact=False, rtol=1e-9)


def test_inner_cv_gap_counts_the_series():
    _, _, ds, st = stacked_world()
    assert models.n_series(ds) == len(cfg.ASSETS)
    assert models.n_series(st) == len(cfg.ASSETS) * len(cfg.STACK_LOOKBACKS)
    assert models.inner_cv(ds).gap == len(cfg.ASSETS) * cfg.LABEL_HORIZON
    assert models.inner_cv(st).gap == len(cfg.ASSETS) * len(cfg.STACK_LOOKBACKS) * cfg.LABEL_HORIZON
    assert models.inner_cv().gap == len(cfg.ASSETS) * cfg.LABEL_HORIZON          # frames without an asset level
    assert models.n_series(pd.DataFrame({"a": [1, 2]})) == len(cfg.ASSETS)


def test_lstm_runs_on_stacked_sequences():
    if not models.HAS_TORCH:
        print("      (skipped: PyTorch not installed)")
        return
    _, _, ds, st = stacked_world()
    original = models.REGISTRY["lstm"]
    models.REGISTRY["lstm"] = lambda: models.LSTMModel(seeds=(0,), max_epochs=2, patience=1)
    try:
        out = walkforward.run(["lstm"], ["P"], [2016], st, verbose=False,
                              score_signal=cfg.PRIMARY_LOOKBACK, extra_features=cfg.STACK_EXTRA_FEATURES)
    finally:
        models.REGISTRY["lstm"] = original
    expected = ds[ds.index.get_level_values("date").year == 2016].index
    assert out.index.sort_values().equals(expected.sort_values())
    assert out["score"].between(0, 1).all()


# ---------------------------------------------------------------------------
# Effective sample size
# ---------------------------------------------------------------------------

def toy_dataset(n_weeks=60, stacked=False):
    dates = pd.date_range("2010-01-01", periods=n_weeks, freq="W-FRI")
    frames = []
    for lookback in ((13, 26, 52) if stacked else (52,)):
        f = pd.DataFrame({"date": dates, "asset": f"cocoa|{lookback}" if stacked else "cocoa",
                          "y": 1.0, "t1": dates + pd.Timedelta(weeks=4)})
        if stacked:
            f["base_asset"] = "cocoa"
        frames.append(f)
    return pd.concat(frames).sort_values(["date", "asset"]).set_index(["date", "asset"])


def test_average_uniqueness_of_weekly_rows_with_four_week_labels():
    u = stacking.average_uniqueness(toy_dataset())
    assert np.allclose(u.iloc[8:-8], 0.25), "weekly rows with 4-week labels share each return with 3 others"
    assert 0.25 <= u.mean() <= 0.35


def test_stacking_does_not_add_independent_observations():
    single, triple = toy_dataset(120), toy_dataset(120, stacked=True)
    u1, u3 = stacking.average_uniqueness(single), stacking.average_uniqueness(triple)
    assert np.allclose(u3.iloc[24:-24], 1 / 12)
    assert abs(u1.sum() - u3.sum()) < 1e-9, "three trades on the same return path add rows, not observations"
    assert len(triple) == 3 * len(single)


def test_effective_sample_table_on_the_synthetic_world():
    _, _, ds, st = stacked_world()
    table = stacking.effective_sample_table(ds, st)
    last = [i for i in table.index if "all labelled" in i[1]]
    prim, stk = table.loc[last[0]], table.loc[last[1]]
    assert abs(prim["mean_uniqueness"] - 0.25) < 0.02
    assert abs(prim["effective_rows"] - stk["effective_rows"]) < 1e-6 * prim["effective_rows"] + 1.0
    assert stk["nominal_rows"] > 2.5 * prim["nominal_rows"]
    bands = stacking.training_bands(table)
    assert bands["effective"][1] < bands["nominal"][0] * 1.0 + bands["nominal"][1]
    assert bands["effective"][1] < bands["nominal"][1] / 3


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def test_holm_adjustment():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    adj = ev.holm_adjust(p)
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert (adj >= p).all() and (adj <= 1).all()
    assert np.isnan(ev.holm_adjust([0.2, np.nan])[1]) and ev.holm_adjust([0.2, np.nan])[0] == 0.2


def test_paired_auc_gap_is_zero_for_identical_scores_and_signed_otherwise():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2019-01-04", periods=200, freq="W-FRI")
    idx = pd.MultiIndex.from_product([dates, ["cocoa", "coffee"]], names=["date", "asset"])
    y = rng.integers(0, 2, len(idx)).astype(float)
    good = y + rng.normal(0, 1.0, len(idx))
    noise = rng.normal(size=len(idx))
    same = ev.paired_auc_gap(pd.DataFrame({"a": good, "b": good, "y": y}, index=idx), draws=200)
    assert same["auc_diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    better = ev.paired_auc_gap(pd.DataFrame({"a": good, "b": noise, "y": y}, index=idx), draws=300)
    assert better["auc_diff"] > 0.1 and better["ci_low"] > 0 and better["p_value"] < 0.05


def test_regime_tables_run_on_synthetic_forecasts():
    _, _, ds, st = stacked_world()
    years = [2016, 2017]
    primary = walkforward.run(["ridge"], ["P", "PCWF"], years, ds, verbose=False)
    stacked = walkforward.run(["ridge"], ["P", "PCWF"], years, st, verbose=False,
                              score_signal=cfg.PRIMARY_LOOKBACK, extra_features=cfg.STACK_EXTRA_FEATURES)
    table = stacking.regime_auc_table(ds, primary, stacked, start="2016-01-01", draws=50)
    assert set(table.index) == {("ridge", "P"), ("ridge", "PCWF")}
    assert np.allclose(table["stacked_minus_primary"], table["auc_stacked"] - table["auc_primary"])
    assert ((table["ci_low"] <= table["ci_high"]) | table["ci_low"].isna()).all()


def test_regime_table_only_compares_the_feature_sets_both_regimes_ran():
    """The main run also has the weather-in-time sets (PWT, PCWFT); the stacked run has only the core sets."""
    _, _, ds, st = stacked_world()
    years = [2016, 2017]
    primary = walkforward.run(["ridge"], ["P", "PCWF", "PWT"], years, ds, verbose=False)
    stacked = walkforward.run(["ridge"], ["P", "PCWF"], years, st, verbose=False,
                              score_signal=cfg.PRIMARY_LOOKBACK, extra_features=cfg.STACK_EXTRA_FEATURES)
    table = stacking.regime_auc_table(ds, primary, stacked, start="2016-01-01", draws=50)
    assert set(table.index) == {("ridge", "P"), ("ridge", "PCWF")}
    pairs = stacking.H1_PAIRS
    stacking.H1_PAIRS = [("PCWF", "P")]                         # only the feature sets present in this small run
    try:
        tests = stacking.h1_tests(ds, primary, start="2016-01-01", draws=50)
    finally:
        stacking.H1_PAIRS = pairs
    assert list(tests.index.get_level_values("comparison")) == ["PCWF minus P"]
    assert tests["p_holm_primary"].notna().all()


# ---------------------------------------------------------------------------
# Weather history
# ---------------------------------------------------------------------------

def test_weather_starts_before_prices_so_the_dataset_can_start_earlier():
    assert pd.Timestamp(cfg.WEATHER_START_DATE) + pd.DateOffset(years=cfg.WEATHER_MIN_YEARS) <= pd.Timestamp(cfg.START_DATE) + pd.DateOffset(days=10)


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
