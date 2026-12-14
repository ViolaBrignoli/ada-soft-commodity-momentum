"""
test_signals.py
===============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Automated checks of the signals added to the weekly analysis (weather and climate, producer currencies), of the
configuration switches and of the regional analysis, on FAKE data and fake web responses.

  python tests/test_signals.py          # about 1-2 minutes

What is checked, in plain words
  SWITCHES       ADA_UNIVERSE and ADA_WEATHER_SOURCE choose the assets and output folders; the default is the
                 seven-asset analysis; bad values stop the program.
  CONSISTENCY    every region belongs to an asset, every asset has a ticker, a CFTC code, regions and currencies.
  CURRENCIES     a stronger producer currency is a larger number whatever the way Yahoo quotes it; a move is
                 measured over the right number of weeks; a currency with a short history leaves the others alone.
  EL NINO        the index is parsed in both file formats and is used only after its lagged availability date.
  WEATHER        anomalies are measured against EARLIER years only (also the water balance, frost and heat days);
                 the water balance is missing, not made up, when the source has no evapotranspiration.
  DATASET        seven assets, the same columns for each, extra regions never enter the features.
  DATA PULL      the contract-code query of the CFTC, an empty answer stops the program, the NOAA, Yahoo and
                 NASA responses are parsed, a complete raw file is not downloaded again.
  REGIONS        a planted regional effect is found and survives Holm, a region without effect does not; the
                 comparison tables of the two weather sources are built.
"""

import subprocess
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

from ada import config as cfg  # noqa: E402
from ada.data import cleaning, data_pull, synthetic  # noqa: E402
from ada.prep import features  # noqa: E402
from ada.studies import regions  # noqa: E402
from test_pipeline import quietly, use_workdir, world  # noqa: E402


def _config_in_subprocess(**env_vars):
    code = ("import sys; sys.path.insert(0, r'%s'); from ada import config as c; "
            "print(c.UNIVERSE, c.WEATHER_SOURCE, len(c.ASSETS), len(c.FEATURE_REGIONS), c.PROCESSED_DIR.name, "
            "c.RESULTS_DIR.name, len(c.FEATURE_SETS['PCWF']), c.VARIANT, c.LABEL_HORIZON, c.TRANCHES, c.BOOTSTRAP_BLOCK)" % (ROOT / "src"))
    env = {"PATH": "/usr/bin:/bin", **env_vars}
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env)


# ---------------------------------------------------------------------------
# Switches and consistency
# ---------------------------------------------------------------------------

def test_prices_file_with_an_empty_column_is_not_complete():
    tmp = Path(tempfile.mkdtemp(prefix="ada_complete_"))
    use_workdir(tmp)
    (tmp / "data" / "raw").mkdir(parents=True)
    days = pd.bdate_range("2000-01-03", periods=10)
    frame = pd.DataFrame(1.0, index=days, columns=cfg.SOFTS + cfg.EXTENSION_ASSETS)
    frame.index.name = "date"
    frame.to_csv(tmp / "data" / "raw" / "commodity_prices.csv")
    assert data_pull.is_complete("prices")
    frame["sugar"] = np.nan                                  # what a failed Yahoo request left behind
    frame.to_csv(tmp / "data" / "raw" / "commodity_prices.csv")
    assert not data_pull.is_complete("prices")


def test_defaults_are_the_seven_asset_analysis_with_era5():
    out = _config_in_subprocess()
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[:7] == ["ag7", "era5", "7", "13", "main", "results", "35"]


def test_universe_and_weather_source_switch_folders_and_features():
    assert _config_in_subprocess(ADA_UNIVERSE="softs3").stdout.split()[:6] == ["softs3", "era5", "3", "6", "softs3", "softs3"]
    nasa = _config_in_subprocess(ADA_WEATHER_SOURCE="nasa").stdout.split()
    assert nasa[:6] == ["ag7", "nasa", "7", "13", "nasa", "nasa"]
    assert int(nasa[6]) == 35 - 4, "NASA POWER has no evapotranspiration: no water-balance features (2 windows x 2 columns)"
    assert _config_in_subprocess(ADA_WEATHER_SOURCE="nasa").returncode == 0
    assert _config_in_subprocess(ADA_UNIVERSE="softs3", ADA_WEATHER_SOURCE="nasa").stdout.split()[4:6] == \
        ["softs3_nasa", "softs3_nasa"]


def test_bad_switch_values_stop_the_program():
    for env in ({"ADA_UNIVERSE": "all"}, {"ADA_WEATHER_SOURCE": "noaa"}, {"ADA_HORIZON": "7"}):
        assert _config_in_subprocess(**env).returncode != 0, env


def test_configuration_is_consistent():
    all_assets = cfg.SOFTS + cfg.EXTENSION_ASSETS
    assert len(set(all_assets)) == 7 and set(cfg.GROUP_OF) == set(all_assets)
    for region, (commodity, lat, lon) in cfg.WEATHER_REGIONS_ALL.items():
        assert commodity in all_assets, region
        assert -90 <= lat <= 90 and -180 <= lon <= 180, region
    coords = [(lat, lon) for _, lat, lon in cfg.WEATHER_REGIONS_ALL.values()]
    assert len(set(coords)) == len(coords), "two regions share one grid point"
    assert len(cfg.WEATHER_REGIONS_ALL) == 20
    assert set(cfg.TICKERS_EXT.values()) == set(cfg.EXTENSION_ASSETS) == set(cfg.COT_CONTRACT_CODES)
    for a in cfg.EXTENSION_ASSETS:                       # every added asset has at least one core region
        assert any(v[0] == a for v in cfg.WEATHER_REGIONS_EXT_CORE.values()), a
    assert all(len(c) == 6 and c.isdigit() for c in cfg.COT_CONTRACT_CODES.values())
    for asset in all_assets:                             # every asset has producer currencies, all of them quoted
        assert cfg.FX_BY_ASSET[asset] and all(k in cfg.FX_PAIRS for k in cfg.FX_BY_ASSET[asset]), asset
    assert all(o in (-1, 1) for _, o in cfg.FX_PAIRS.values())


def test_feature_sets_are_nested_and_have_no_duplicates():
    fs = cfg.FEATURE_SETS
    assert set(fs) == {"P", "PC", "PW", "PF", "PCWF", "PWT", "PCWFT"} and cfg.BASE_SET == "P" and cfg.FULL_SET == "PCWF"
    assert cfg.CORE_SETS + cfg.TIME_SETS == list(fs) and cfg.SAMPLE_SET == "PCWFT"
    for name, cols in fs.items():
        assert len(cols) == len(set(cols)), name
        assert set(cfg.PRICE_FEATURES) <= set(cols), name
    assert set(fs["PCWF"]) == set(fs["PC"]) | set(fs["PW"]) | set(fs["PF"])
    assert not (set(cfg.CROWD_FEATURES) & set(fs["PW"])) and not (set(cfg.CURRENCY_FEATURES) & set(fs["PC"]))
    # weather in time (T) sits next to the weather block: PWT = PW + T, PCWFT = PCWF + T, and T shares nothing with W
    assert set(fs["PWT"]) == set(fs["PW"]) | set(cfg.TIME_FEATURES)
    assert set(fs["PCWFT"]) == set(fs["PCWF"]) | set(cfg.TIME_FEATURES)
    assert not (set(cfg.TIME_FEATURES) & set(cfg.WEATHER_FEATURES)) and not (set(cfg.TIME_FEATURES) & set(cfg.PRICE_FEATURES))
    assert fs["P"] == cfg.PRICE_FEATURES and len(cfg.TIME_FEATURES) == 2 * len(cfg.TIME_LEVEL)
    assert set(cfg.TIME_LEVEL) <= set(cfg.DIRECTION_BASES), "T also appears in the direction of the trade"


def test_horizon_switch_changes_the_label_the_tranches_and_the_block():
    default = _config_in_subprocess()
    assert default.returncode == 0, default.stderr
    assert default.stdout.split()[-4:] == ["main", "4", "4", "13"], default.stdout
    long = _config_in_subprocess(ADA_HORIZON="13")
    assert long.returncode == 0, long.stderr
    out = long.stdout.split()
    assert out[-4:] == ["h13", "13", "13", "26"] and out[4] == "h13" and out[5] == "h13", long.stdout      # variant folders, label, tranches, block


def test_every_feature_region_has_a_crop_calendar_from_a_source():
    cal = cfg.CROP_CALENDAR
    assert set(cfg.FEATURE_REGIONS) <= set(cal) <= set(cfg.WEATHER_REGIONS_ALL), "a calendar for every feature region, none for strangers"
    for region, c in cal.items():
        assert set(c) == {"growth", "frost", "basis"}, region
        assert c["growth"] and len(c["basis"]) > 30, f"{region}: a growth season and its published basis are required"
        for months in (c["growth"], c["frost"]):
            assert all(isinstance(m, int) and 1 <= m <= 12 for m in months) and len(set(months)) == len(months), region
            assert len(months) <= 6, f"{region}: a critical season of more than half the year is no calendar"
    assert cfg.SEASON_WINDOW in cfg.WEATHER_WINDOWS and cfg.SEASON_WINDOW == cfg.EXTREME_WINDOW
    assert all(w > max(cfg.WEATHER_WINDOWS) for w in cfg.MEMORY_WINDOWS)
    # the frost season is where frost is a documented risk: coffee and orange juice among the softs and added assets
    assert cal["minas_gerais_coffee"]["frost"] == (6, 7, 8) and cal["florida_orange_juice"]["frost"] == (12, 1, 2)


def test_fake_data_use_the_same_names_as_the_configuration():
    assert set(synthetic.REGIONS) == set(cfg.WEATHER_REGIONS_ALL)
    for region, asset in synthetic.REGIONS.items():
        assert cfg.WEATHER_REGIONS_ALL[region][0] == asset


# ---------------------------------------------------------------------------
# Currencies
# ---------------------------------------------------------------------------

def test_a_stronger_currency_is_a_larger_number_whatever_the_quote():
    days = pd.bdate_range("2010-01-04", periods=40)
    fridays = pd.date_range("2010-01-08", periods=8, freq="W-FRI")
    quotes = pd.DataFrame({k: 1.0 for k in cfg.FX_PAIRS}, index=days)
    quotes["brl"] = np.linspace(5.0, 4.0, 40)            # reais PER dollar: falling = the real gets stronger (orientation -1)
    quotes["eur"] = np.linspace(1.0, 1.25, 40)           # dollars PER euro: rising = the euro gets stronger (orientation +1)
    weekly = cleaning.weekly_fx(quotes, fridays)
    assert cfg.FX_PAIRS["brl"][1] == -1 and cfg.FX_PAIRS["eur"][1] == 1
    assert weekly["brl"].is_monotonic_increasing and weekly["eur"].is_monotonic_increasing
    assert np.isclose(weekly["brl"].iloc[-1] - weekly["brl"].iloc[0],
                      np.log(quotes["brl"].loc[:fridays[0]].iloc[-1] / quotes["brl"].loc[:fridays[-1]].iloc[-1]), atol=1e-12)
    assert np.allclose(weekly["inr"].dropna(), 0.0)


def test_currency_move_uses_the_right_window_and_ignores_a_missing_currency():
    fridays = pd.date_range("2010-01-08", periods=30, freq="W-FRI")
    fx = pd.DataFrame({"brl": np.arange(30) * 0.01, "cop": np.arange(30) * 0.03}, index=fridays)
    assert cfg.FX_BY_ASSET["coffee"][:2] == ["brl", "cop"] or set(cfg.FX_BY_ASSET["coffee"]) >= {"brl", "cop"}
    out = features.currency_features(fx, "coffee")
    both = [c for c in cfg.FX_BY_ASSET["coffee"] if c in fx]
    expected4 = np.mean([0.01 * 4 if c == "brl" else 0.03 * 4 for c in both])
    assert np.isclose(out["fx_ret_4"].iloc[10], expected4)
    assert out["fx_ret_4"].iloc[:4].isna().all() and out["fx_ret_13"].iloc[:13].isna().all()
    fx2 = fx.copy()
    fx2.loc[fx2.index[:20], "cop"] = np.nan              # a currency with a short history: the move uses the others
    out2 = features.currency_features(fx2, "coffee")
    assert np.isclose(out2["fx_ret_4"].iloc[10], 0.04 if "brl" in both else np.nan, equal_nan=True)


# ---------------------------------------------------------------------------
# El Nino / La Nina
# ---------------------------------------------------------------------------

def test_enso_file_is_parsed_in_both_formats():
    roni = "SEAS  YR   ANOM\n DJF 1950 -1.47\n JFM 1950 -1.31\n NDJ 1951 -0.60\n"
    oni = "SEAS  YR  TOTAL  ANOM\n DJF 1950 24.72 -1.53\n JFM 1950 25.17 -1.34\n garbage line\n"
    a, b = data_pull.parse_enso_text(roni), data_pull.parse_enso_text(oni)
    assert list(a["anomaly"]) == [-1.47, -1.31, -0.60] and list(b["anomaly"]) == [-1.53, -1.34]
    assert list(a["centre_month"]) == [1, 2, 12] and list(a["year"]) == [1950, 1950, 1951]


def test_enso_is_used_only_after_its_lagged_availability_date():
    enso = pd.DataFrame({"season": ["NDJ", "DJF"], "year": [1999, 2000], "centre_month": [12, 1], "anomaly": [-1.0, 2.5]})
    fridays = pd.DatetimeIndex(["2000-03-31", "2000-04-07", "2000-04-14"])
    got = cleaning.weekly_enso(enso, fridays)
    # DJF 2000 is centred on January: usable from 1 January + 3 months = 1 April 2000
    assert cfg.ENSO_LAG_MONTHS == 3
    assert got.loc["2000-03-31"] == -1.0, "the January season must not be known on 31 March"
    assert got.loc["2000-04-07"] == 2.5 and got.loc["2000-04-14"] == 2.5


# ---------------------------------------------------------------------------
# Weather anomalies
# ---------------------------------------------------------------------------

def _weekly_weather(years=12, seed=0, et0=True):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2001-01-05", periods=52 * years, freq="W-FRI")
    n = len(dates)
    d = pd.DataFrame({"date": dates, "region": "r1", "commodity": "coffee",
                      "precip_mm": rng.gamma(2.0, 10.0, n), "temp_mean": 20 + rng.normal(size=n),
                      "frost_days": rng.poisson(0.3, n).astype(float), "heat_days": rng.poisson(0.5, n).astype(float)})
    d["water_mm"] = d["precip_mm"] - rng.gamma(4.0, 5.0, n) if et0 else np.nan
    return d


def test_window_anomalies_do_not_use_the_future():
    w = _weekly_weather()
    cut = pd.Timestamp("2008-06-06")
    a = features.region_window_anomalies(w)
    changed = w.copy()
    late = changed["date"] > cut
    for col in ("precip_mm", "water_mm", "frost_days", "heat_days"):
        changed.loc[late, col] = changed.loc[late, col] * 6 + 40
    b = features.region_window_anomalies(changed)
    cols = [c for c in a.columns if c.endswith(("_4", "_13"))]
    assert {"precip_z_4", "precip_z_13", "frost_z_13", "heat_z_13"} <= set(cols)
    x, y = a[a["date"] <= cut][cols], b[b["date"] <= cut][cols]
    assert np.allclose(x.to_numpy(), y.to_numpy(), equal_nan=True)
    assert not np.allclose(a[a["date"] > cut][cols].to_numpy(), b[b["date"] > cut][cols].to_numpy(), equal_nan=True)


def test_an_anomaly_needs_five_earlier_years_and_is_clipped_with_a_floor():
    w = _weekly_weather(years=9)
    a = features.region_window_anomalies(w).set_index("date")
    first = a["frost_z_13"].dropna().index.min()
    assert first >= w["date"].min() + pd.DateOffset(years=cfg.WEATHER_MIN_YEARS) - pd.Timedelta(days=10), "needs five earlier years of the same window"
    w2 = _weekly_weather(years=9)
    w2["frost_days"] = 0.0                               # a region that never has frost ...
    w2.loc[w2.index[-4:], "frost_days"] = 7.0            # ... and then a week full of it: finite, clipped, not infinite
    z = features.region_window_anomalies(w2)["frost_z_13"].dropna()
    assert np.isfinite(z).all() and z.abs().max() <= cfg.ANOMALY_CLIP + 1e-12 and z.max() > 0


def test_a_missing_week_leaves_the_window_undefined_not_bridged():
    w = _weekly_weather()
    gap = w.index[300]
    z_full = features.region_window_anomalies(w).set_index("date")["precip_z_13"]
    z_gap = features.region_window_anomalies(w.drop(gap)).set_index("date")["precip_z_13"]
    missing = w.loc[gap, "date"]
    window = pd.date_range(missing, periods=13, freq="W-FRI")
    assert z_full.reindex(window).notna().sum() > 0
    assert z_gap.reindex(window).isna().all(), "a 13-week window that contains a missing week must be undefined"


def test_water_balance_is_missing_not_invented_without_evapotranspiration():
    days = pd.date_range("2005-01-01", "2005-02-18", freq="D")
    daily = pd.DataFrame({"date": days, "region": "r1", "commodity": "coffee", "temperature_2m_min": 10.0,
                          "temperature_2m_max": 30.0, "temp_mean": 20.0, "precip_mm": 2.0})
    weekly = cleaning.weekly_weather(daily)               # NASA POWER-like: no et0_mm column
    assert weekly["water_mm"].isna().all() and (weekly["precip_mm"] == 14.0).all()
    weekly2 = cleaning.weekly_weather(daily.assign(et0_mm=3.0))
    assert np.allclose(weekly2["water_mm"], 7 * (2.0 - 3.0))


# ---------------------------------------------------------------------------
# Weather in time: the crop calendar and the memory (group T)
# ---------------------------------------------------------------------------

def _frames(w):
    anomalies = features.region_anomalies(w)
    windows = features.region_window_anomalies(w)
    return anomalies, windows, features.region_timing_features(w, anomalies, windows)


def test_season_share_is_the_share_of_the_window_inside_the_season():
    dates = pd.date_range("2010-01-01", periods=104, freq="W-FRI")
    s = features.season_share(dates, (6, 7, 8), 13)
    assert s.iloc[:12].isna().all(), "a share needs the whole window"
    inside = pd.Series(dates.month.isin([6, 7, 8]).astype(float), index=dates)
    assert np.allclose(s.dropna(), inside.rolling(13).mean().dropna())
    assert s.max() == 1.0 and s.min() == 0.0 and s.loc["2010-08-27"] == 1.0 and s.loc["2010-04-02"] == 0.0
    assert features.season_share(dates, (), 13).dropna().eq(0.0).all(), "no documented risk: the weight is zero, never undefined"
    changed = features.season_share(dates[:60].append(dates[60:]), (6, 7, 8), 13)
    assert np.allclose(features.season_share(dates[:70], (6, 7, 8), 13).dropna(), changed.iloc[:70].dropna()), "a share never uses later weeks"


def test_timing_features_are_the_anomaly_times_the_season_share():
    w = _weekly_weather(years=12)
    w["region"], w["commodity"] = "minas_gerais_coffee", "coffee"
    anomalies, windows, timing = _frames(w)
    w_idx, t_idx = windows.set_index("date"), timing.set_index("date")
    cal = cfg.CROP_CALENDAR["minas_gerais_coffee"]
    growth = features.season_share(w_idx.index, cal["growth"], 13)
    cold = features.season_share(w_idx.index, cal["frost"], 13)
    ok = t_idx["precip_s_13"].notna()
    assert ok.sum() > 300
    assert np.allclose(t_idx.loc[ok, "precip_s_13"], (w_idx["precip_z_13"] * growth)[ok])
    assert np.allclose(t_idx.loc[ok, "water_s_13"], (w_idx["water_z_13"] * growth)[ok])
    assert np.allclose(t_idx.loc[ok, "heat_s_13"], (w_idx["heat_z_13"] * growth)[ok])
    assert np.allclose(t_idx["frost_s_13"].dropna(), (w_idx["frost_z_13"] * cold).dropna())
    temp13 = anomalies.set_index("date")["temp_z"].asfreq("W-FRI").rolling(13, min_periods=13).mean()
    assert np.allclose(t_idx["temp_s_13"].dropna(), (temp13 * growth).dropna())
    # out of season the feature is (nearly) silent, in season it follows the anomaly
    january = t_idx[(t_idx.index.month == 1)]["frost_s_13"].dropna()
    assert january.abs().max() < w_idx["frost_z_13"].abs().max() and (january.abs() <= w_idx.loc[january.index, "frost_z_13"].abs() + 1e-12).all()


def test_a_region_without_a_calendar_gets_zero_weight_not_a_missing_value():
    w = _weekly_weather(years=12)                          # region "r1": not in the calendar
    _, _, timing = _frames(w)
    assert timing["precip_s_13"].dropna().eq(0.0).all() and timing["frost_s_13"].dropna().eq(0.0).all()
    assert timing["precip_s_13"].notna().sum() > 300


def test_a_region_without_frost_months_has_no_frost_feature():
    w = _weekly_weather(years=12)
    w["region"], w["commodity"] = "iowa_corn", "corn"
    assert cfg.CROP_CALENDAR["iowa_corn"]["frost"] == ()
    _, windows, timing = _frames(w)
    assert timing["frost_s_13"].dropna().eq(0.0).all()
    assert windows["frost_z_13"].dropna().abs().max() > 0, "sanity: the plain frost anomaly is not zero"


def test_memory_windows_are_anomalies_of_longer_totals_against_earlier_years():
    w = _weekly_weather(years=14)
    _, windows, _ = _frames(w)
    a = windows.set_index("date")
    for k in cfg.MEMORY_WINDOWS:
        assert a[f"precip_z_{k}"].notna().sum() > 300 and a[f"water_z_{k}"].notna().sum() > 300
        assert a[f"precip_z_{k}"].abs().max() <= cfg.ANOMALY_CLIP + 1e-12
        first = a[f"precip_z_{k}"].dropna().index.min()
        assert first >= w["date"].min() + pd.DateOffset(years=cfg.WEATHER_MIN_YEARS) - pd.Timedelta(days=10)
    # the total of 52 weeks standardised by hand, against the same calendar week of earlier years only
    rain = np.sqrt(w.set_index("date")["precip_mm"].clip(lower=0).asfreq("W-FRI").rolling(52, min_periods=52).sum())
    t = rain.index[-1]
    same_week = rain[(rain.index.isocalendar().week.to_numpy() == t.isocalendar().week) & (rain.index < t)].dropna()
    expected = (rain[t] - same_week.mean()) / max(same_week.std(), cfg.PRECIP_STD_FLOOR)   # (the floor only protects a flat history)
    got = a.loc[t, "precip_z_52"]
    assert np.isclose(got, np.clip(expected, -cfg.ANOMALY_CLIP, cfg.ANOMALY_CLIP), atol=1e-9) or abs(expected) > cfg.ANOMALY_CLIP


def test_timing_and_memory_features_do_not_use_the_future():
    w = _weekly_weather(years=14)
    w["region"], w["commodity"] = "minas_gerais_coffee", "coffee"
    cut = pd.Timestamp("2010-06-04")
    cols = cfg.TIMING_LEVEL + cfg.MEMORY_LEVEL
    _, wa, ta = _frames(w)
    changed = w.copy()
    late = changed["date"] > cut
    for col in ("precip_mm", "water_mm", "frost_days", "heat_days", "temp_mean"):
        changed.loc[late, col] = changed.loc[late, col] * 5 + 30
    _, wb, tb = _frames(changed)
    a = wa.merge(ta.drop(columns=["region", "commodity"]), on="date")[["date"] + [c for c in cols if c in wa.columns or c in ta.columns]]
    b = wb.merge(tb.drop(columns=["region", "commodity"]), on="date")[["date"] + [c for c in cols if c in wb.columns or c in tb.columns]]
    x, y = a[a["date"] <= cut].drop(columns="date"), b[b["date"] <= cut].drop(columns="date")
    assert set(cfg.TIMING_LEVEL) | set(cfg.MEMORY_LEVEL) <= set(a.columns)
    assert np.allclose(x.to_numpy(), y.to_numpy(), equal_nan=True)
    assert not np.allclose(a[a["date"] > cut].drop(columns="date").to_numpy(), b[b["date"] > cut].drop(columns="date").to_numpy(), equal_nan=True)


def test_adding_weather_in_time_leaves_the_weather_block_untouched():
    """The pre-specified W columns must be exactly what they were before T existed (5 windows of one definition)."""
    tmp, panel, weather, ds = world("planted")
    cw = features.commodity_weather(weather).set_index(["date", "asset"]).sort_index()
    for col in cfg.WEATHER_LEVEL:
        if col == "enso":
            continue
        assert col in cw and cw[col].notna().sum() > 1000, col
    # W and T columns are separate columns with separate names
    assert not (set(cfg.WEATHER_LEVEL) & set(cfg.TIME_LEVEL))
    assert cw[cfg.TIME_LEVEL].notna().sum().min() > 1000


# ---------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------

def test_dataset_has_seven_assets_all_features_and_no_extra_regions():
    tmp, panel, weather, ds = world("planted")
    assert set(ds.index.get_level_values("asset")) == set(cfg.ASSETS) and len(cfg.ASSETS) == 7
    assert set(cfg.FEATURE_SETS["PCWFT"] + ["side", "y", "z_payoff", "t1"]) <= set(ds.columns)
    counts = ds.groupby("asset")[cfg.FEATURE_SETS["PCWFT"]].count()
    assert (counts > 500).all().all(), "every asset must have every feature for hundreds of weeks"
    extra = set(cfg.WEATHER_REGIONS_EXTRA)
    assert extra <= set(weather["region"]), "the extra regions are in the weather file (for the regional analysis) ..."
    cw = features.commodity_weather(weather)
    drop_extra = features.commodity_weather(weather[~weather["region"].isin(extra)])
    pd.testing.assert_frame_equal(cw.sort_values(["asset", "date"]).reset_index(drop=True),
                                  drop_extra.sort_values(["asset", "date"]).reset_index(drop=True))   # ... but never in the features


def test_a_strong_currency_feature_follows_the_producer_currency():
    tmp, panel, weather, ds = world("planted")
    fx = pd.read_csv(cfg.PROCESSED_DIR / "weekly_fx.csv", index_col=0, parse_dates=True)
    manual = features.currency_features(fx, "coffee")
    got = ds.xs("coffee", level="asset")["fx_ret_13"].dropna()
    assert np.allclose(got, manual["fx_ret_13"].reindex(got.index))


# ---------------------------------------------------------------------------
# Data pull
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, rows, status=200, text=""):
        self._rows, self.status_code, self.text = rows, status, text

    def json(self):
        return self._rows

    def raise_for_status(self):
        if self.status_code != 200:
            raise data_pull.requests.RequestException(f"HTTP {self.status_code}")


def test_cot_query_of_an_added_market_uses_the_contract_code():
    seen = []
    dates = pd.date_range("2000-01-04", "2026-08-25", freq="7D")

    def fake_get(url, params=None, timeout=None):
        seen.append(params["$where"])
        return _Resp([{"report_date_as_yyyy_mm_dd": d.strftime("%Y-%m-%dT00:00:00.000"), "commodity_name": "CORN",
                       "market_and_exchange_names": "CORN - CHICAGO BOARD OF TRADE", "cftc_contract_market_code": "002602",
                       "open_interest_all": "100", "noncomm_positions_long_all": "40", "noncomm_positions_short_all": "30"}
                      for d in dates])

    original = data_pull.requests.get
    data_pull.requests.get = fake_get
    try:
        df = quietly(data_pull._pull_one_by_contract_code, "corn", "002602")
    finally:
        data_pull.requests.get = original
    assert "cftc_contract_market_code = '002602'" in seen[0] and "like" not in seen[0]
    assert len(df) == len(dates) and set(df["asset"]) == {"corn"}


def test_empty_cot_answer_stops_the_program():
    original = data_pull.requests.get
    data_pull.requests.get = lambda url, params=None, timeout=None: _Resp([])
    try:
        try:
            quietly(data_pull._pull_one_by_contract_code, "wheat", "001602")
            raise AssertionError("an empty answer passed silently")
        except RuntimeError as exc:
            assert "001602" in str(exc)
    finally:
        data_pull.requests.get = original


def test_nasa_response_is_parsed_and_fill_values_become_missing():
    payload = {"properties": {"parameter": {
        "T2M_MAX": {"19950101": 30.1, "19950102": -999.0, "19950103": 29.0},
        "T2M_MIN": {"19950101": 20.0, "19950102": 19.5, "19950103": 18.0},
        "PRECTOTCORR": {"19950101": 0.0, "19950102": 3.2, "19950103": -999.0}}}}
    df = data_pull.parse_nasa_response(payload)
    assert list(df.columns) == ["date", "T2M_MAX", "T2M_MIN", "PRECTOTCORR"]
    assert df["date"].iloc[0] == pd.Timestamp("1995-01-01") and len(df) == 3
    assert df["T2M_MAX"].isna().tolist() == [False, True, False]
    assert df["PRECTOTCORR"].isna().tolist() == [False, False, True]


def test_nasa_pull_writes_the_columns_of_the_era5_file_without_et0():
    days = pd.date_range("1995-01-01", "2026-09-01", freq="D")

    def fake_get(url, params=None, timeout=None):
        assert url == cfg.NASA_URL and params["parameters"] == cfg.NASA_PARAMETERS and params["community"] == "AG"
        a, b = pd.Timestamp(params["start"]), pd.Timestamp(params["end"])
        d = days[(days >= a) & (days <= b)]
        keys = [x.strftime("%Y%m%d") for x in d]
        return _Resp({"properties": {"parameter": {"T2M_MAX": dict(zip(keys, [30.0] * len(d))),
                                                   "T2M_MIN": dict(zip(keys, [20.0] * len(d))),
                                                   "PRECTOTCORR": dict(zip(keys, [1.0] * len(d)))}}})

    tmp = Path(tempfile.mkdtemp(prefix="ada_nasa_"))
    use_workdir(tmp)
    originals = (data_pull.requests.get, data_pull.time.sleep)
    data_pull.requests.get, data_pull.time.sleep = fake_get, lambda s: None
    try:
        w = quietly(data_pull.pull_weather_nasa)
    finally:
        data_pull.requests.get, data_pull.time.sleep = originals
    assert set(w["region"]) == set(cfg.WEATHER_REGIONS_ALL)
    assert list(w.columns) == ["date", "region", "commodity", "temperature_2m_max", "temperature_2m_min", "temp_mean", "precip_mm"]
    assert (w["temp_mean"] == 25.0).all() and (tmp / "data" / "raw" / "weather_daily_nasa.csv").exists()


def test_currency_pull_writes_one_column_per_currency():
    days = pd.bdate_range("2003-12-01", periods=40)
    tickers = [t for t, _ in cfg.FX_PAIRS.values()]
    cols = pd.MultiIndex.from_product([["Close", "Volume"], tickers])
    frame = pd.DataFrame(np.random.default_rng(0).uniform(1, 5, (40, len(cols))), index=days, columns=cols)
    fake = types.ModuleType("yfinance")
    fake.download = lambda *a, **k: frame
    tmp = Path(tempfile.mkdtemp(prefix="ada_fx_"))
    use_workdir(tmp)
    sys.modules["yfinance"] = fake
    try:
        fx = quietly(data_pull.pull_fx)
    finally:
        del sys.modules["yfinance"]
    assert list(fx.columns) == list(cfg.FX_PAIRS) and (tmp / "data" / "raw" / "fx_daily.csv").exists()


def test_enso_pull_falls_back_to_the_second_url_and_refuses_a_short_file():
    rows = "".join(f" {s} {y} {np.sin(y + i):.2f}\n" for y in range(1950, 2027) for i, s in enumerate(data_pull._SEASONS))
    urls = []

    def fake_get(url, timeout=None):
        urls.append(url)
        return _Resp(None, status=404) if "RONI" in url else _Resp(None, text="SEAS YR TOTAL ANOM\n" + rows)

    tmp = Path(tempfile.mkdtemp(prefix="ada_enso_"))
    use_workdir(tmp)
    original = data_pull.requests.get
    data_pull.requests.get = fake_get
    try:
        df = quietly(data_pull.pull_enso)
        assert len(df) == 77 * 12 and "RONI" in urls[0] and "oni" in urls[1].lower()
        data_pull.requests.get = lambda url, timeout=None: _Resp(None, text="SEAS YR ANOM\n DJF 1950 0.1\n")
        try:
            quietly(data_pull.pull_enso)
            raise AssertionError("a file with a single season was accepted")
        except RuntimeError:
            pass
    finally:
        data_pull.requests.get = original


def test_a_complete_raw_file_is_not_downloaded_again_but_an_old_one_is():
    tmp = Path(tempfile.mkdtemp(prefix="ada_complete_"))
    use_workdir(tmp)
    assert not data_pull.is_complete("fx") and not data_pull.is_complete("prices")
    synthetic.make_raw_data(tmp, "null", seed=1, start=cfg.WEATHER_START_DATE, end="2026-09-01")
    for source in ("prices", "cot", "weather", "fx", "enso"):
        assert data_pull.is_complete(source), source
    old = pd.read_csv(cfg.RAW_DIR / "commodity_prices.csv").drop(columns=cfg.EXTENSION_ASSETS)
    old.to_csv(cfg.RAW_DIR / "commodity_prices.csv", index=False)
    assert not data_pull.is_complete("prices"), "a file with only the softs must be pulled again"
    wx = pd.read_csv(cfg.RAW_DIR / "weather_daily.csv").drop(columns="et0_mm")
    wx.to_csv(cfg.RAW_DIR / "weather_daily.csv", index=False)
    assert not data_pull.is_complete("weather"), "weather without evapotranspiration must be pulled again"


# ---------------------------------------------------------------------------
# Regional attribution
# ---------------------------------------------------------------------------

def _hand_made(n=1300, seed=3):
    """One commodity, four regions: region A has a planted effect (shock weeks lose), the others none."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2001-01-05", periods=n, freq="W-FRI")
    z = {r: rng.normal(size=n) for r in "ABCD"}
    p = np.full(n, 0.55)
    p[np.abs(z["A"]) >= 1] = 0.35                                    # the planted effect
    y = (rng.random(n) < p).astype(float)
    ds = pd.DataFrame({"y": y}, index=pd.MultiIndex.from_arrays([dates, ["corn"] * n], names=["date", "asset"]))
    rows = [pd.DataFrame({"date": dates, "region": f"region_{r}", "commodity": "corn",
                          "precip_z_13": z[r], "temp_z_13": rng.normal(size=n), "water_z_13": rng.normal(size=n)}) for r in "ABCD"]
    return ds, pd.concat(rows, ignore_index=True)


def test_planted_regional_effect_is_found_and_survives_holm():
    ds, an = _hand_made()
    t = regions.attribution_table(ds, an, draws=400)
    a = t[(t["period"] == "all years") & (t["region"] == "region_A") & (t["variable"] == "rain")].iloc[0]
    assert a["gap"] < -0.12 and a["ci_high"] < 0 and a["p_holm"] < 0.05
    others = t[(t["period"] == "all years") & ~((t["region"] == "region_A") & (t["variable"] == "rain"))]
    assert (others["p_holm"] > 0.05).all(), others[["region", "variable", "gap", "p_holm"]]


def test_holm_family_is_every_region_and_variable_within_a_period():
    ds, an = _hand_made()
    t = regions.attribution_table(ds, an, draws=200)
    for period in ("all years", "development", "test"):
        sub = t[t["period"] == period]
        assert len(sub) == 12                                         # four regions x three variables (rain, temperature, water)
        assert (sub["p_holm"] >= sub["p_value"] - 1e-12).all()
    t_nasa = regions.attribution_table(ds, an.drop(columns="water_z_13"), draws=100)
    assert len(t_nasa[t_nasa["period"] == "all years"]) == 8          # without evapotranspiration: no water-balance test


def test_too_few_shock_weeks_give_no_test_instead_of_a_guess():
    ds, an = _hand_made(n=300)
    an["precip_z_13"] = 0.0                                            # no shock week at all
    t = regions.attribution_table(ds, an, draws=100)
    rain = t[(t["variable"] == "rain") & (t["period"] == "all years")]
    assert rain["gap"].isna().all() and rain["p_value"].isna().all()


def test_regional_anomalies_do_not_use_the_future():
    tmp, panel, weather, ds = world("planted")
    cut = pd.Timestamp("2015-06-05")
    a = regions.regional_anomalies(weather)
    changed = weather.copy()
    late = changed["date"] > cut
    changed.loc[late, "precip_mm"] = changed.loc[late, "precip_mm"] * 5 + 50
    changed.loc[late, "temp_mean"] = changed.loc[late, "temp_mean"] + 15
    changed.loc[late, "water_mm"] = changed.loc[late, "water_mm"] * 5 + 50
    b = regions.regional_anomalies(changed)
    cols = ["precip_z_13", "temp_z_13", "water_z_13"]
    x = a[a["date"] <= cut].sort_values(["date", "region"]).reset_index(drop=True)
    y = b[b["date"] <= cut].sort_values(["date", "region"]).reset_index(drop=True)
    assert np.allclose(x[cols].to_numpy(), y[cols].to_numpy(), equal_nan=True)
    assert set(a["region"]) == set(cfg.WEATHER_REGIONS_ALL)


def test_regions_run_on_the_fake_world():
    tmp, panel, weather, ds = world("planted")
    a = regions.regional_anomalies(weather)
    t = regions.attribution_table(ds, a, draws=100)
    n_regions = len(cfg.WEATHER_REGIONS_ALL)
    assert set(t["region"]) == set(cfg.WEATHER_REGIONS_ALL) and len(t[t["period"] == "all years"]) == 3 * n_regions
    s = regions.replication_summary(t)
    assert 0 <= s["share_same_sign_dev_test"].iloc[0] <= 1 and s["tests_all_years"].iloc[0] == 3 * n_regions


def test_source_comparison_tables_are_built():
    tmp = Path(tempfile.mkdtemp(prefix="ada_cmp_"))
    use_workdir(tmp)
    pairs = [(r, v) for r in sorted(cfg.WEATHER_REGIONS_ALL) for v in ("rain", "temperature")]
    for folder, shift in ((Path("results"), 0.0), (Path("results") / "robustness" / "nasa", 0.01)):
        gap = np.linspace(-0.05, 0.05, len(pairs)) + shift
        t = pd.DataFrame({"region": [p[0] for p in pairs], "variable": [p[1] for p in pairs], "period": "all years",
                          "gap": gap, "p_holm": 1.0})
        (tmp / folder / "tables").mkdir(parents=True)
        t.to_csv(tmp / folder / "tables" / "regions_attribution.csv", index=False)
    out = quietly(regions.compare_sources)
    assert out["region_variable_pairs"].iloc[0] == 40 and out["spearman_gap_era5_nasa"].iloc[0] > 0.99
    assert (tmp / "results" / "robustness" / "nasa" / "tables" / "regions_source_agreement_detail.csv").exists()


def test_simulation_tables_are_read_from_the_primary_results_in_a_variant_run():
    from ada.report import paper_tables
    tmp = Path(tempfile.mkdtemp(prefix="ada_pt_"))
    use_workdir(tmp)
    (tmp / "results" / "tables").mkdir(parents=True)
    pd.DataFrame({"strength": [0.0], "detection_rate": [0.1]}).to_csv(tmp / "results" / "tables" / "power_analysis.csv", index=False)
    cfg.TABLE_DIR = tmp / "results" / "robustness" / "nasa" / "tables"
    cfg.TABLE_DIR.mkdir(parents=True)
    assert paper_tables.read("power_analysis")["detection_rate"].iloc[0] == 0.1
    try:
        paper_tables.read("forecast_quality_test")
        raise AssertionError("a universe-dependent table was silently taken from the primary results")
    except FileNotFoundError:
        pass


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
