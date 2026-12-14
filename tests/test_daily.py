"""
test_daily.py
=============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Automated checks of the daily analysis with a one-week label (prep/daily.py, studies/daily.py), on FAKE data.

  python tests/test_daily.py          # about 1 minute

What is checked, in plain words
  LABEL          the label looks exactly 5 trading days ahead and says when it will be known (t1).
  NO LOOK-AHEAD  features at a date do not change when prices after that date are scrambled; a COT report is used only
                 7 days after its date; weekly weather and El Nino are the values of the last completed Friday.
  CURRENCIES     a stronger producer currency is a larger number, measured over 20 and 65 trading days.
  VALIDATION     training labels never reach into the test year; the inner cross-validation gap is a whole label.
  EFFECTIVE SIZE a 5-day label on daily rows has uniqueness 0.2: five times more rows are worth one independent
                 observation each, not five.
  STRATEGIES     the daily backtest runs 5 tranches and is annualised with 252 days.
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
from ada.forecast import models, validation, walkforward  # noqa: E402
from ada.prep import daily, features  # noqa: E402
from ada.studies import daily as study  # noqa: E402
from test_pipeline import quietly, world  # noqa: E402

_CACHE = {}


def daily_world():
    """The daily dataset of the synthetic planted world (built once)."""
    tmp, panel, weather, ds_weekly = world("planted")
    if "ds" not in _CACHE or _CACHE["tmp"] != tmp:
        _CACHE["ds"] = quietly(daily.build_daily_dataset)
        _CACHE["tmp"] = tmp
    return tmp, ds_weekly, _CACHE["ds"]


# ---------------------------------------------------------------------------
# Label and features of one asset
# ---------------------------------------------------------------------------

def _prices(n=700, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(0.01 * rng.normal(size=n) + 0.0005)), index=idx)


def test_label_looks_five_trading_days_ahead_and_t1_is_the_fifth_day():
    p = _prices()
    d = daily.asset_daily(p).dropna(subset=["side", "y"])
    t = d.index[300]
    pos = p.index.get_loc(t)
    payoff = d.loc[t, "side"] * np.log(p.iloc[pos + cfg.DAILY_LABEL_DAYS] / p.iloc[pos])
    assert d.loc[t, "y"] == float(payoff > 0)
    assert d.loc[t, "t1"] == p.index[pos + cfg.DAILY_LABEL_DAYS]
    assert d.loc[t, "horizon_rows"] == cfg.DAILY_LABEL_DAYS
    assert np.isclose(d.loc[t, "ret_next"], p.iloc[pos + 1] / p.iloc[pos] - 1)
    last = daily.asset_daily(p).iloc[-cfg.DAILY_LABEL_DAYS:]
    assert last["y"].isna().all(), "the last 5 days have no label yet"


def test_price_features_do_not_depend_on_the_future():
    p = _prices()
    cut = p.index[400]
    q = p.copy()
    q[q.index > cut] = q[q.index > cut] * np.random.default_rng(1).lognormal(0, 0.3, (q.index > cut).sum())
    a, b = daily.asset_daily(p), daily.asset_daily(q)
    cols = ["vol_26", "mom_4", "mom_13", "mom_26", "mom_52", "side"]
    pd.testing.assert_frame_equal(a.loc[:cut, cols], b.loc[:cut, cols], check_exact=False, rtol=1e-12)
    assert not np.allclose(a.loc[cut:, "y"].dropna().to_numpy()[:50], b.loc[cut:, "y"].dropna().to_numpy()[:50]), \
        "sanity: the labels of the first days after the cut-off do look at the (scrambled) future"


def test_mom_windows_are_trading_days():
    p = _prices()
    d = daily.asset_daily(p)
    t = d.index[500]
    pos = p.index.get_loc(t)
    for weeks, days in cfg.DAILY_MOM_DAYS.items():
        raw = np.log(p.iloc[pos] / p.iloc[pos - days])
        assert np.isclose(d.loc[t, f"mom_{weeks}"] * d.loc[t, "vol_26"] * np.sqrt(days / cfg.TRADING_DAYS), raw)


# ---------------------------------------------------------------------------
# Positioning, currencies, weekly signals on a daily calendar
# ---------------------------------------------------------------------------

def test_a_cot_report_is_used_only_seven_days_after_its_date():
    tuesdays = pd.date_range("2008-01-01", periods=200, freq="7D")
    rng = np.random.default_rng(0)
    cot = pd.DataFrame({"date": tuesdays, "asset": "coffee", "open_interest": 1000.0,
                        "noncomm_long": 300 + 20 * rng.normal(size=200), "noncomm_short": 250.0})
    dates = pd.bdate_range("2010-01-04", "2010-12-31")
    pos = daily._positioning(cot, "coffee", dates)
    assert cfg.DAILY_COT_LAG_DAYS == 7
    report = pd.Timestamp("2010-06-01")                                    # a Tuesday
    assert report in set(tuesdays)
    same_week = pos.loc[report: report + pd.Timedelta(days=6), "crowd_z"]
    next_tuesday = pos.loc[report + pd.Timedelta(days=7), "crowd_z"]
    weekly = cot.assign(net=(cot["noncomm_long"] - cot["noncomm_short"]) / cot["open_interest"]).set_index("date")["net"]
    z = (weekly - weekly.rolling(cfg.CROWD_WINDOW, min_periods=cfg.CROWD_MIN_PERIODS).mean()) / \
        weekly.rolling(cfg.CROWD_WINDOW, min_periods=cfg.CROWD_MIN_PERIODS).std()
    assert np.isclose(next_tuesday, z.loc[report]), "the report is usable from the Tuesday one week later"
    assert not np.isclose(same_week.to_numpy(), z.loc[report]).any(), "and not before"


def test_daily_currency_move_is_measured_over_trading_days_and_signed_by_orientation():
    days = pd.bdate_range("2009-01-01", periods=300)
    fx = pd.DataFrame({k: 1.0 for k in cfg.FX_PAIRS}, index=days)
    fx["brl"] = np.linspace(5.0, 3.0, 300)               # reais per dollar falling: the real strengthens
    fx["cop"] = np.linspace(2000.0, 1500.0, 300)
    out = daily._currency(fx, "coffee", pd.DatetimeIndex(days[100:200]))
    assert cfg.FX_BY_ASSET["coffee"] == ["brl", "cop"] and cfg.DAILY_FX_DAYS == {4: 20, 13: 65}
    t = days[150]
    pos = days.get_loc(t)
    expected = np.mean([np.log(fx[k].iloc[pos - 20] / fx[k].iloc[pos]) for k in ("brl", "cop")])
    assert np.isclose(out.loc[t, "fx_ret_4"], expected) and expected > 0


def test_weekly_signals_on_a_daily_calendar_are_those_of_the_last_completed_friday():
    fridays = pd.date_range("2010-01-08", periods=10, freq="W-FRI")
    weekly = pd.DataFrame({"precip_z_13": np.arange(10.0)}, index=fridays)
    days = pd.bdate_range("2010-01-08", "2010-03-12")
    got = daily._weekly_to_daily(weekly, days)["precip_z_13"]
    assert got.loc["2010-01-08"] == 0.0 and got.loc["2010-01-11"] == 0.0 and got.loc["2010-01-14"] == 0.0
    assert got.loc["2010-01-15"] == 1.0 and got.loc["2010-01-18"] == 1.0
    assert got.loc["2010-03-12"] == 9.0


# ---------------------------------------------------------------------------
# The dataset of the fake world
# ---------------------------------------------------------------------------

def test_daily_dataset_has_every_feature_one_row_per_asset_and_day_and_matches_the_weekly_weather():
    tmp, weekly, ds = daily_world()
    assert set(ds.index.get_level_values("asset")) == set(cfg.ASSETS)
    assert not ds.index.duplicated().any()
    assert set(cfg.FEATURE_SETS["PCWF"] + ["side", "y", "z_payoff", "t1", "ret_next", "horizon_rows"]) <= set(ds.columns)
    assert ds[cfg.FEATURE_SETS["PCWF"]].notna().all().all() and (ds["side"] != 0).all()
    n_days = ds.groupby("asset").size()
    assert (n_days > 4000).all(), "about 5,000 trading days per asset in 20 years of the fake world"
    assert len(ds) > 4.5 * len(weekly), "about five times as many rows as the weekly dataset (holidays and the edges take a few)"
    labelled = ds[ds["y"].notna()]
    assert (pd.to_datetime(labelled["t1"]) > labelled.index.get_level_values("date")).all()
    fridays = ds[ds.index.get_level_values("date").dayofweek == 4].index.intersection(weekly.index)
    for col in ("precip_z_13", "temp_z_13", "frost_z_13", "heat_z_13", "enso"):
        assert np.allclose(ds.loc[fridays, col], weekly.loc[fridays, col]), f"{col}: a Friday must equal the weekly dataset"


def test_daily_walkforward_forecasts_ignore_the_future():
    tmp, weekly, ds = daily_world()
    year = 2016
    scrambled = ds.copy()
    rng = np.random.default_rng(2)
    dates = scrambled.index.get_level_values("date")
    from_year = pd.to_datetime(scrambled["t1"]).to_numpy() >= np.datetime64(f"{year}-01-01")
    for col in ["y", "z_payoff", "ret_next"]:
        scrambled.loc[from_year, col] = rng.permutation(scrambled.loc[from_year, col].to_numpy())
    after = dates >= pd.Timestamp(f"{year + 1}-01-01")
    for col in cfg.FEATURE_SETS["PCWF"]:
        scrambled.loc[after, col] = rng.permutation(scrambled.loc[after, col].to_numpy())
    a = walkforward.run(["ridge"], ["PCWF"], [year], ds, verbose=False)
    b = walkforward.run(["ridge"], ["PCWF"], [year], scrambled, verbose=False)
    pd.testing.assert_series_equal(a["score"], b["score"], check_exact=False, rtol=1e-9)


def test_daily_training_labels_never_reach_into_the_test_year_and_the_inner_gap_is_a_whole_label():
    tmp, weekly, ds = daily_world()
    t1 = pd.to_datetime(ds["t1"]).to_numpy()
    for year, train, test in validation.purged_expanding_splits(ds, [2013, 2016, 2019]):
        assert t1[train].max() < np.datetime64(f"{year}-01-01")
    assert models.inner_cv(ds).gap == len(cfg.ASSETS) * cfg.DAILY_LABEL_DAYS
    assert models.inner_cv(weekly).gap == len(cfg.ASSETS) * cfg.LABEL_HORIZON


# ---------------------------------------------------------------------------
# Effective size and strategies
# ---------------------------------------------------------------------------

def _toy(n=120, assets=("a", "b")):
    idx = pd.MultiIndex.from_product([pd.bdate_range("2015-01-05", periods=n), list(assets)], names=["date", "asset"])
    ds = pd.DataFrame({"y": 1.0, "horizon_rows": cfg.DAILY_LABEL_DAYS}, index=idx)
    ds["t1"] = pd.Series(idx.get_level_values("date")).shift(-cfg.DAILY_LABEL_DAYS * len(assets)).to_numpy()
    return ds


def test_a_five_day_label_on_daily_rows_has_uniqueness_one_fifth():
    u = study.average_uniqueness_daily(_toy())
    assert np.allclose(u.iloc[20:-20], 1 / cfg.DAILY_LABEL_DAYS)
    assert 0.2 <= u.mean() <= 0.3
    assert np.isclose(u.sum(), len(u) / cfg.DAILY_LABEL_DAYS, rtol=0.1), "n daily rows are worth about n / 5 observations"


def test_effective_sample_table_on_the_fake_world_is_below_the_row_count():
    tmp, weekly, ds = daily_world()
    t = study.effective_sample_table(ds)
    assert (t["effective_rows"] < t["nominal_rows"]).all()
    assert (t["mean_uniqueness"].between(0.19, 0.3)).all()
    assert t["nominal_rows"].is_monotonic_increasing


def test_daily_backtest_runs_five_tranches_with_the_daily_calendar():
    tmp, weekly, ds = daily_world()
    out = study.daily_strategies(ds.loc[ds.index.get_level_values("date") >= "2018-01-01"],
                                 pd.DataFrame(columns=["score", "conviction", "model", "fset"]))
    assert {"buy_hold", "momentum"} <= set(out)
    mom = out["momentum"]
    assert mom["net"].notna().sum() > 1000 and (mom["turnover"] >= 0).all()
    assert mom["gross"].iloc[:cfg.DAILY_TRANCHES - 1].abs().sum() == 0.0, "no position until all 5 tranches exist"
    with ev.annualisation(cfg.TRADING_DAYS):
        daily_sharpe = ev.sharpe(mom["net"])
    x = mom["net"].dropna()
    assert np.isclose(daily_sharpe, x.mean() / x.std() * np.sqrt(cfg.TRADING_DAYS))
    assert ev.PERIODS == 52, "the weekly annualisation is restored afterwards"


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
