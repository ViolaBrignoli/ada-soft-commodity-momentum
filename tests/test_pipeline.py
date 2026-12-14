"""
test_pipeline.py
================

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Automated checks that the weekly pipeline does what the paper claims, run on FAKE
data (src/ada/data/synthetic.py), never on the real data.

  python tests/test_pipeline.py          # runs everything, a few minutes
  python -m pytest tests                 # the same checks through pytest (all test files)

What is checked, in plain words
  TIMING          the COT report is never used before it was published;
                  weather weeks are complete; prices are Friday closes.
                  (currencies, El Nino and the daily dataset: test_signals.py, test_daily.py)
  NO LOOK-AHEAD   if everything after a cut-off date is scrambled, the features
                  at or before the cut-off do not change. If the walk-forward
                  loop is given scrambled future data, its forecasts for a year
                  do not change either.
  VALIDATION      training rows never overlap the test year (purge).
  CORRECTNESS     portfolio accounting, tranche averaging, costs, bootstrap.
  DATA PULL       with the internet replaced by fake responses: the sugar
                  duplicate rows are resolved, the other markets are fetched by contract code, a dropped
                  connection is retried, the date chunks tile the whole period, all seven tickers are renamed.
  END TO END      random-walk world  -> no model finds skill (AUC near 0.5);
                  planted-effect world -> crowding features raise the AUC.
"""

import contextlib
import io
import shutil
import sys
import tempfile
import traceback
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from ada.data import cleaning  # noqa: E402
from ada import config as cfg  # noqa: E402
from ada.data import data_pull  # noqa: E402
from ada.evaluate import evaluation as ev  # noqa: E402
from ada.prep import features  # noqa: E402
from ada.forecast import models  # noqa: E402
from ada.evaluate import strategies as st  # noqa: E402
from ada.data import synthetic  # noqa: E402
from ada.forecast import validation  # noqa: E402
from ada.forecast import walkforward  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def use_workdir(path) -> None:
    """Point every module at a temporary work folder (the modules read cfg at call time)."""
    path = Path(path)
    cfg.WORK = path
    cfg.RAW_DIR = path / "data" / "raw"
    cfg.PROCESSED_DIR = path / "data" / "processed"
    cfg.RESULTS_DIR = path / "results"
    cfg.FIG_DIR = cfg.RESULTS_DIR / "figures"
    cfg.TABLE_DIR = cfg.RESULTS_DIR / "tables"


def quietly(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


_CACHE = {}


def world(variant: str, seed: int = 7):
    """Build (and cache) the whole data pipeline for one synthetic world."""
    key = (variant, seed)
    if key not in _CACHE:
        tmp = Path(tempfile.mkdtemp(prefix=f"ada_{variant}_"))
        use_workdir(tmp)
        synthetic.make_raw_data(tmp, variant, seed=seed)
        panel, weather = quietly(cleaning.build_panel)
        ds = quietly(features.build_dataset)
        _CACHE[key] = (tmp, panel, weather, ds)
    tmp, *rest = _CACHE[key]
    use_workdir(tmp)
    return (tmp, *rest)


FEATURE_COLUMNS = list(dict.fromkeys(cfg.FEATURE_SETS["PCWFT"] + ["side"]))      # every feature, weather in time included


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

def test_cot_never_used_before_publication():
    _, panel, _, _ = world("planted")
    used = panel.dropna(subset=["report_date"])
    gap = (used["date"] - used["report_date"]).dt.days
    assert gap.min() >= cfg.COT_LAG_DAYS, f"a COT report was used {gap.min()} days after its date"
    assert gap.max() <= cfg.COT_LAG_DAYS + cfg.COT_MAX_STALENESS_DAYS, "a stale COT report was used"


def test_weekly_weather_matches_daily_sums():
    tmp, _, weather, _ = world("planted")
    daily = pd.read_csv(cfg.RAW_DIR / "weather_daily.csv", parse_dates=["date"])
    row = weather[(weather["region"] == "ghana_cocoa")].iloc[500]
    d = daily[(daily["region"] == "ghana_cocoa") & (daily["date"] > row["date"] - pd.Timedelta(days=7))
              & (daily["date"] <= row["date"])]
    assert len(d) == 7
    assert np.isclose(d["precip_mm"].sum(), row["precip_mm"])
    assert np.isclose(d["temp_mean"].mean(), row["temp_mean"])
    assert np.isclose((d["precip_mm"] - d["et0_mm"]).sum(), row["water_mm"]), "water balance = rain minus evapotranspiration"
    assert row["frost_days"] == (d["temperature_2m_min"] <= cfg.FROST_C).sum()
    assert row["heat_days"] == (d["temperature_2m_max"] >= cfg.HEAT_C).sum()
    assert (weather["date"].dt.dayofweek == 4).all(), "weather weeks must end on a Friday"


def test_prices_are_friday_closes():
    _, panel, _, _ = world("planted")
    assert (panel["date"].dt.dayofweek == 4).all()
    daily = pd.read_csv(cfg.RAW_DIR / "commodity_prices.csv", index_col=0, parse_dates=True)
    friday = panel[(panel["asset"] == "coffee")].iloc[300]
    week = daily.loc[friday["date"] - pd.Timedelta(days=4): friday["date"], "coffee"].dropna()
    assert np.isclose(week.iloc[-1], friday["price"])


# ---------------------------------------------------------------------------
# No look-ahead
# ---------------------------------------------------------------------------

def test_features_do_not_depend_on_the_future():
    tmp, _, _, ds_a = world("planted")
    cutoff = pd.Timestamp("2015-06-26")                      # a Friday
    work_b = Path(tempfile.mkdtemp(prefix="ada_scrambled_"))
    (work_b / "data").mkdir(parents=True)
    shutil.copytree(cfg.RAW_DIR, work_b / "data" / "raw")
    rng = np.random.default_rng(0)

    prices = pd.read_csv(work_b / "data" / "raw" / "commodity_prices.csv", index_col=0, parse_dates=True)
    after = prices.index > cutoff
    prices.loc[after] = prices.loc[after] * rng.lognormal(0, 0.3, size=(after.sum(), prices.shape[1]))
    prices.to_csv(work_b / "data" / "raw" / "commodity_prices.csv")

    cot = pd.read_csv(work_b / "data" / "raw" / "cot_legacy.csv", parse_dates=["date"])
    after = cot["date"] > cutoff - pd.Timedelta(days=10)
    for col in ["open_interest", "noncomm_long", "noncomm_short"]:
        cot.loc[after, col] = rng.permutation(cot.loc[after, col].to_numpy())
    cot.to_csv(work_b / "data" / "raw" / "cot_legacy.csv", index=False)

    wx = pd.read_csv(work_b / "data" / "raw" / "weather_daily.csv", parse_dates=["date"])
    after = wx["date"] > cutoff
    for col in ["precip_mm", "temp_mean"]:
        wx.loc[after, col] = rng.permutation(wx.loc[after, col].to_numpy()) * 3
    for col in ["et0_mm", "temperature_2m_min", "temperature_2m_max"]:
        wx.loc[after, col] = rng.permutation(wx.loc[after, col].to_numpy()) * 2
    wx.to_csv(work_b / "data" / "raw" / "weather_daily.csv", index=False)

    fx = pd.read_csv(work_b / "data" / "raw" / "fx_daily.csv", index_col=0, parse_dates=True)
    after = fx.index > cutoff
    fx.loc[after] = fx.loc[after] * rng.lognormal(0, 0.2, size=(after.sum(), fx.shape[1]))
    fx.to_csv(work_b / "data" / "raw" / "fx_daily.csv")

    enso = pd.read_csv(work_b / "data" / "raw" / "enso_seasonal.csv")
    avail = [pd.Timestamp(int(y), int(m), 1) + pd.DateOffset(months=cfg.ENSO_LAG_MONTHS)
             for y, m in zip(enso["year"], enso["centre_month"])]
    after = np.array([a > cutoff for a in avail])
    enso.loc[after, "anomaly"] = rng.permutation(enso.loc[after, "anomaly"].to_numpy()) + 3.0
    enso.to_csv(work_b / "data" / "raw" / "enso_seasonal.csv", index=False)

    use_workdir(work_b)
    quietly(cleaning.build_panel)
    ds_b = quietly(features.build_dataset)
    use_workdir(tmp)

    a = ds_a[FEATURE_COLUMNS][ds_a.index.get_level_values("date") <= cutoff]
    b = ds_b[FEATURE_COLUMNS][ds_b.index.get_level_values("date") <= cutoff]
    assert a.index.equals(b.index), "the set of usable rows changed when only the future changed"
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)
    changed_later = ds_a[FEATURE_COLUMNS].loc[ds_a.index.get_level_values("date") > cutoff + pd.Timedelta(weeks=60)]
    assert not changed_later.equals(ds_b[FEATURE_COLUMNS].reindex(changed_later.index)), \
        "sanity: the scrambling should change later rows"


def test_weather_climatology_needs_five_prior_years():
    _, _, weather, _ = world("planted")
    anomalies = features.region_anomalies(weather)
    first = anomalies.dropna(subset=["precip_z"]).groupby("region")["date"].min()
    start = weather["date"].min()
    assert (first >= start + pd.DateOffset(years=cfg.WEATHER_MIN_YEARS) - pd.Timedelta(days=10)).all()


# ---------------------------------------------------------------------------
# Validation design
# ---------------------------------------------------------------------------

def test_purged_splits_never_leak_the_test_year():
    _, _, _, ds = world("planted")
    t1 = pd.to_datetime(ds["t1"]).to_numpy()
    dates = ds.index.get_level_values("date").to_numpy()
    count = 0
    for year, train, test in validation.purged_expanding_splits(ds, cfg.DEV_YEARS + cfg.TEST_YEARS):
        start = np.datetime64(f"{year}-01-01")
        assert t1[train].max() < start, f"year {year}: a training label is only known after the test year starts"
        assert dates[train].max() < start
        assert (dates[test] >= start).all() and (dates[test] < np.datetime64(f"{year + 1}-01-01")).all()
        assert set(train).isdisjoint(test)
        assert ds["y"].iloc[train].notna().all()
        count += 1
    assert count == len(cfg.DEV_YEARS + cfg.TEST_YEARS)


def test_walkforward_forecasts_ignore_the_future():
    _, _, _, ds = world("planted")
    year = 2016
    scrambled = ds.copy()
    rng = np.random.default_rng(1)
    dates = scrambled.index.get_level_values("date")
    labels = ["y", "z_payoff", "ret_next"]
    # every label that is not fully known before the test year starts, including
    # the late-December rows whose 4-week outcome falls into January
    from_year = pd.to_datetime(scrambled["t1"]).to_numpy() >= np.datetime64(f"{year}-01-01")
    for col in labels:
        scrambled.loc[from_year, col] = rng.permutation(scrambled.loc[from_year, col].to_numpy())
    after = dates >= pd.Timestamp(f"{year + 1}-01-01")
    for col in cfg.FEATURE_SETS["PCWF"]:
        scrambled.loc[after, col] = rng.permutation(scrambled.loc[after, col].to_numpy())
    for name in ("ridge", "logit"):
        a = walkforward.run([name], ["PCWF"], [year], ds, verbose=False)
        b = walkforward.run([name], ["PCWF"], [year], scrambled, verbose=False)
        pd.testing.assert_series_equal(a["score"], b["score"], check_exact=False, rtol=1e-9)


def test_lstm_windows_never_look_ahead_or_cross_assets():
    values = np.arange(40, dtype=float).reshape(20, 2)
    codes = np.array([0] * 10 + [1] * 10)
    w = models.build_windows(values, codes, np.array([3, 10, 19]), 5)
    assert list(w[0, :, 0]) == [0.0, 0.0, 2.0, 4.0, 6.0]     # padded at the start, ends at its own row
    assert w[0, -1, 0] == values[3, 0] and w[1, -1, 0] == values[10, 0] and w[2, -1, 0] == values[19, 0]
    assert (w[1, :-1, :] == 0).all(), "the first week of an asset must not see the previous asset"
    assert w[2, :, 0].max() == values[19, 0], "a window must end at its own row"


# ---------------------------------------------------------------------------
# Portfolio accounting and statistics
# ---------------------------------------------------------------------------

def test_tranche_average_and_backtest_accounting():
    idx = pd.date_range("2020-01-03", periods=8, freq="W-FRI")
    w = pd.DataFrame({a: np.arange(1.0, 9.0) * 0.01 * (i + 1) for i, a in enumerate(cfg.ASSETS)}, index=idx)
    avg = st.tranche_average(w)
    assert avg.iloc[:3].isna().all().all(), "the portfolio is only fully invested after 4 weekly tranches"
    assert np.allclose(avg.iloc[5], w.iloc[2:6].mean())

    ret = pd.DataFrame(0.01, index=idx, columns=cfg.ASSETS)
    bt = st.run_backtest(avg.fillna(0.0), ret, cost_bps=10.0)
    gross_expected = (avg.fillna(0.0) * 0.01).sum(axis=1)
    turnover_expected = avg.fillna(0.0).diff().abs().sum(axis=1)
    turnover_expected.iloc[0] = 0.0
    assert np.allclose(bt["gross"], gross_expected)
    assert np.allclose(bt["turnover"], turnover_expected)
    assert np.allclose(bt["net"], bt["gross"] - bt["turnover"] * 10 / 1e4)


def test_weights_use_side_conviction_and_volatility_target():
    idx = pd.date_range("2020-01-03", periods=3, freq="W-FRI")
    n = len(cfg.ASSETS)
    sides = np.array([1.0, -1.0] * n)[:n]
    convs = np.array([1.0, 1.0, 0.5, 0.0] * n)[:n]
    side = pd.DataFrame([sides] * 3, index=idx, columns=cfg.ASSETS)
    vol = pd.DataFrame(0.20, index=idx, columns=cfg.ASSETS)
    conv = pd.DataFrame([convs] * 3, index=idx, columns=cfg.ASSETS)
    w = st.vol_scaled_weights(side, vol, conv).iloc[0]
    unit = cfg.TARGET_VOL / 0.20 / n
    assert np.allclose(w.to_numpy(), sides * convs * unit)


def test_bootstrap_behaves():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2015-01-02", periods=400, freq="W-FRI")
    good = pd.Series(0.002 + 0.01 * rng.normal(size=400), index=idx)
    noise = pd.Series(0.01 * rng.normal(size=400), index=idx)
    res = ev.bootstrap_sharpe(good, draws=400)
    assert res["ci_low"] < res["estimate"] < res["ci_high"]
    null = ev.bootstrap_sharpe(noise, noise.shift(1).fillna(0), draws=400)
    assert null["p_value"] > 0.05
    idx2 = ev.circular_block_indices(100, 13, np.random.default_rng(0))
    assert len(idx2) == 100 and idx2.min() >= 0 and idx2.max() < 100


def test_sharpe_is_invariant_to_leverage():
    x = np.random.default_rng(0).normal(0.001, 0.01, 300)
    assert np.isclose(ev.sharpe(x), ev.sharpe(5 * x))


# ---------------------------------------------------------------------------
# Data pull with a fake internet
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status_code, self.text = payload, status, str(payload)[:100]

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_cot_pull_resolves_duplicate_sugar_contracts():
    tmp = Path(tempfile.mkdtemp(prefix="ada_pull_"))
    use_workdir(tmp)
    weeks = pd.date_range("2001-01-02", periods=60, freq="7D")

    def fake_get(url, params=None, timeout=None):
        where = params["$where"]
        if "like" in where:                                    # the softs are found by a fragment of the name
            fragment = where.split("'%")[1].split("%'")[0]
        else:                                                  # the other markets by their contract code
            code = where.split("= '")[1].split("'")[0]
            fragment = {v: k for k, v in cfg.COT_CONTRACT_CODES.items()}[code].upper()
        rows = []
        for d in weeks:
            base = dict(report_date_as_yyyy_mm_dd=d.strftime("%Y-%m-%dT00:00:00.000"), commodity_name=fragment,
                        market_and_exchange_names=f"{fragment} - EXCHANGE", cftc_contract_market_code="000000",
                        open_interest_all="100000", noncomm_positions_long_all="30000",
                        noncomm_positions_short_all="25000")
            rows.append(base)
            if fragment == "SUGAR" and d.week % 2 == 0:          # a small second contract
                rows.append({**base, "open_interest_all": "7000", "noncomm_positions_long_all": "0",
                             "noncomm_positions_short_all": "0", "cftc_contract_market_code": "111111"})
        return _FakeResponse(rows)

    original = data_pull.requests.get
    data_pull.requests.get = fake_get
    try:
        cot = quietly(data_pull.pull_cot)
    finally:
        data_pull.requests.get = original
    assert set(cot["asset"]) == set(cfg.SOFTS + cfg.EXTENSION_ASSETS)
    assert not cot.duplicated(["date", "asset"]).any()
    assert (cot["open_interest"] == 100000).all(), "the larger contract must be the one kept"
    assert (tmp / "data" / "raw" / "cot_legacy.csv").exists()
    assert cot["date"].is_monotonic_increasing


def test_weather_pull_retries_and_tiles_the_period():
    tmp = Path(tempfile.mkdtemp(prefix="ada_pull_"))
    use_workdir(tmp)
    calls = {"n": 0, "failed": False}
    seen = []

    def fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        if not calls["failed"] and calls["n"] == 3:
            calls["failed"] = True
            raise data_pull.requests.ConnectionError("dropped connection")
        days = pd.date_range(params["start_date"], params["end_date"], freq="D")
        seen.append((params["start_date"], params["end_date"]))
        return _FakeResponse({"daily": {
            "time": [d.strftime("%Y-%m-%d") for d in days],
            "temperature_2m_max": [30.0] * len(days), "temperature_2m_min": [20.0] * len(days),
            "precipitation_sum": [1.0] * len(days), "et0_fao_evapotranspiration": [4.0] * len(days)}})

    originals = (data_pull.requests.get, data_pull.time.sleep)
    data_pull.requests.get, data_pull.time.sleep = fake_get, lambda s: None
    try:
        weather = quietly(data_pull.pull_weather)
    finally:
        data_pull.requests.get, data_pull.time.sleep = originals
    assert calls["failed"], "the simulated connection drop never happened"
    assert set(weather["region"]) == set(cfg.WEATHER_REGIONS_ALL), "all 20 regions, also the extra ones"
    assert np.allclose(weather["et0_mm"], 4.0)
    per_region = weather.groupby("region")["date"].agg(["min", "max", "count"])
    assert (per_region["min"] == pd.Timestamp(cfg.WEATHER_START_DATE)).all()      # weather starts earlier than prices
    assert (per_region["max"] == pd.Timestamp(cfg.END_DATE)).all()
    assert (per_region["count"] == (pd.Timestamp(cfg.END_DATE) - pd.Timestamp(cfg.WEATHER_START_DATE)).days + 1).all()
    assert not weather.duplicated(["date", "region"]).any(), "chunks must not overlap"
    assert np.allclose(weather["temp_mean"], 25.0)


def test_price_pull_renames_tickers():
    tmp = Path(tempfile.mkdtemp(prefix="ada_pull_"))
    use_workdir(tmp)
    days = pd.bdate_range("2000-01-03", periods=30)
    tickers = list({**cfg.TICKERS, **cfg.TICKERS_EXT})
    cols = pd.MultiIndex.from_product([["Close", "Volume"], tickers])
    frame = pd.DataFrame(np.random.default_rng(0).uniform(10, 20, (30, 2 * len(tickers))), index=days, columns=cols)
    fake = types.ModuleType("yfinance")
    fake.download = lambda *a, **k: frame
    sys.modules["yfinance"] = fake
    try:
        prices = quietly(data_pull.pull_prices)
    finally:
        del sys.modules["yfinance"]
    assert list(prices.columns) == cfg.SOFTS + cfg.EXTENSION_ASSETS
    assert (tmp / "data" / "raw" / "commodity_prices.csv").exists()


def test_price_pull_asks_again_for_a_ticker_yahoo_dropped_and_stops_if_it_stays_missing():
    tmp = Path(tempfile.mkdtemp(prefix="ada_pull_"))
    use_workdir(tmp)
    days = pd.bdate_range("2000-01-03", periods=30)
    tickers = list({**cfg.TICKERS, **cfg.TICKERS_EXT})
    rng = np.random.default_rng(0)

    def frame(cols, empty=()):
        values = rng.uniform(10, 20, (30, len(cols)))
        df = pd.DataFrame(values, index=days, columns=pd.MultiIndex.from_product([["Close"], cols]))
        for c in empty:
            df[("Close", c)] = np.nan
        return df

    calls = []

    def flaky(symbols, **k):                       # the bulk request loses SB=F, the single request returns it
        calls.append(list(symbols))
        return frame(list(symbols), empty=["SB=F"] if len(symbols) > 1 else [])

    def dead(symbols, **k):                        # SB=F never returns
        return frame(list(symbols), empty=["SB=F"])

    fake = types.ModuleType("yfinance")
    sys.modules["yfinance"] = fake
    orig_sleep = data_pull.time.sleep
    data_pull.time.sleep = lambda *_: None
    try:
        fake.download = flaky
        prices = quietly(data_pull.pull_prices)
        assert prices["sugar"].notna().all() and ["SB=F"] in calls
        fake.download = dead
        try:
            quietly(data_pull.pull_prices)
            raise AssertionError("a missing ticker must stop the download")
        except SystemExit as err:
            assert "SB=F" in str(err)
    finally:
        data_pull.time.sleep = orig_sleep
        del sys.modules["yfinance"]


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def _auc(world_name, model, fset):
    _, _, _, ds = world(world_name)
    pred = walkforward.run([model], [fset], cfg.TEST_YEARS, ds, verbose=False)
    return ev.classification_table(pred, ds, start=cfg.TEST_START).loc[(model, fset), "auc"]


def test_null_world_nothing_to_find():
    """Pure random walk: no feature set may show real skill. A leak would push AUC well above 0.5."""
    for fset in ("P", "PCWF"):
        for model in ("logit", "ridge"):
            auc = _auc("null", model, fset)
            assert auc < 0.54, f"{model} {fset}: AUC {auc:.3f} in a world with nothing to find"


def test_planted_world_crowding_is_found():
    base = _auc("planted", "logit", "P")
    with_crowd = _auc("planted", "logit", "PC")
    assert with_crowd > base + 0.01, f"crowding should help: P {base:.3f} vs PC {with_crowd:.3f}"
    assert with_crowd > 0.55


def test_end_to_end_strategy_ranking_in_planted_world():
    _, _, _, ds = world("planted")
    pred = walkforward.run(["ridge", "logit"], ["P", "PCWF"], cfg.TEST_YEARS, ds, verbose=False)
    strategies = st.all_strategies(ds, pred)
    table = ev.performance_table(strategies, start=cfg.TEST_START)
    assert "buy_hold" in table.index and "momentum" in table.index
    assert table.loc["logit|PCWF|filter", "sharpe_net"] > table.loc["momentum", "sharpe_net"]
    assert (table["sharpe_gross"] >= table["sharpe_net"] - 1e-9).all(), "costs can only lower the Sharpe ratio"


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
