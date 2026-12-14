"""
cleaning.py
===========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Stage 2: turns the raw files into clean WEEKLY tables on one calendar.

The calendar is the Friday close. Everything a decision on Friday t may use
must have been known by then, so the timing rules below are the most
important part of this file:

  * PRICES    the last available price of the week (Friday, or the last
              trading day before it if Friday was a holiday).
  * POSITIONING a COT report describes the TUESDAY of a week but is only
              published on Friday after the market closes, so it is usable
              from the Friday one week later (report date + 10 days). The
              merge is "as of": each Friday gets the latest report that was
              already usable, and reports older than two weeks are dropped.
  * WEATHER   Saturday-to-Friday weeks: rain, water balance (rain minus evapotranspiration), frost and
              heat days summed, temperature averaged. Incomplete weeks are discarded.
  * CURRENCIES the Friday close of each producer currency, as its value in dollars (log).
  * CLIMATE   the El Nino / La Nina index of a three-month season is used from the first day of the
              THIRD month after its centre month (about a month after the season ends).

Output (data/processed/):
    weekly_panel.csv     one row per (date, asset): price, positioning
    weekly_weather.csv   one row per (date, region): rain, temperature, water balance, frost and heat days
    weekly_fx.csv        one row per Friday: log value in dollars of each producer currency
    weekly_enso.csv      one row per Friday: the El Nino / La Nina anomaly known by then
Output (results/tables/):
    data_quality.csv     coverage and anomalies, for the data section of the paper

Run:  PYTHONPATH=src python -m ada.data.cleaning
"""

import numpy as np
import pandas as pd

from ada import config as cfg


def _ns(series: pd.Series) -> pd.Series:
    """Datetimes in nanoseconds: merge_asof needs both keys to share one unit."""
    return pd.to_datetime(series).astype("datetime64[ns]")


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

def weekly_prices(daily: pd.DataFrame) -> pd.DataFrame:
    """Daily closes -> Friday closes. A week with no price at all is filled from the week before, once."""
    daily = daily.sort_index()
    weekly = daily.resample("W-FRI").last()
    # The last label can lie after the last observation (an incomplete week).
    weekly = weekly[weekly.index <= daily.index.max() + pd.Timedelta(days=0)]
    weekly = weekly.ffill(limit=1)
    weekly.index.name = "date"
    return weekly[cfg.ASSETS]


# ---------------------------------------------------------------------------
# Positioning
# ---------------------------------------------------------------------------

def aligned_positioning(cot: pd.DataFrame, fridays: pd.DatetimeIndex) -> pd.DataFrame:
    """
    For every Friday and asset, the latest COT report that was usable by then.

    Returns a long table with the report date kept next to the values, so the
    timing can be audited (the tests check that report_date + lag <= date).
    """
    cot = cot.copy()
    cot["date"] = _ns(cot["date"])
    cot["net_spec"] = cot["noncomm_long"] - cot["noncomm_short"]
    cot["net_spec_pct"] = cot["net_spec"] / cot["open_interest"]
    cot["avail_date"] = cot["date"] + pd.Timedelta(days=cfg.COT_LAG_DAYS)

    if cot.duplicated(["date", "asset"]).any():
        raise ValueError("Duplicate (date, asset) rows in the COT file: re-run data_pull.py.")

    left_all = pd.DataFrame({"date": _ns(pd.Series(fridays))}).sort_values("date")
    parts = []
    for asset in cfg.ASSETS:
        right = (cot[cot["asset"] == asset]
                 [["avail_date", "date", "net_spec_pct", "open_interest"]]
                 .rename(columns={"date": "report_date"})
                 .sort_values("avail_date"))
        merged = pd.merge_asof(left_all, right, left_on="date", right_on="avail_date",
                               direction="backward",
                               tolerance=pd.Timedelta(days=cfg.COT_MAX_STALENESS_DAYS))
        merged["asset"] = asset
        parts.append(merged.drop(columns="avail_date"))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------

def weekly_weather(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Daily regional weather -> complete Saturday-to-Friday weeks.

    water_mm is rain minus evapotranspiration (a surplus is positive, a deficit negative); it is missing when the
    source has no evapotranspiration (NASA POWER). frost_days and heat_days count the days of the week below or
    above the agronomic thresholds in cfg.FROST_C and cfg.HEAT_C.
    """
    daily = daily.copy()
    has_et0 = "et0_mm" in daily.columns
    daily["water_mm"] = daily["precip_mm"] - daily["et0_mm"] if has_et0 else np.nan
    daily["frost"] = (daily["temperature_2m_min"] <= cfg.FROST_C).astype(float).where(daily["temperature_2m_min"].notna())
    daily["heat"] = (daily["temperature_2m_max"] >= cfg.HEAT_C).astype(float).where(daily["temperature_2m_max"].notna())
    parts = []
    for region, d in daily.groupby("region"):
        d = d.set_index("date").sort_index()
        wk = d.resample("W-FRI").agg(precip_mm=("precip_mm", "sum"),
                                     temp_mean=("temp_mean", "mean"),
                                     water_mm=("water_mm", lambda x: x.sum(min_count=7) if has_et0 else np.nan),
                                     frost_days=("frost", "sum"), heat_days=("heat", "sum"),
                                     n_days=("precip_mm", "count"))
        wk = wk[wk["n_days"] == 7].drop(columns="n_days")      # drop incomplete weeks
        wk["region"] = region
        wk["commodity"] = d["commodity"].iloc[0]
        parts.append(wk.reset_index().rename(columns={"index": "date"}))
    out = pd.concat(parts, ignore_index=True)
    out.columns.name = None
    return out[["date", "region", "commodity", "precip_mm", "temp_mean", "water_mm", "frost_days", "heat_days"]]


# ---------------------------------------------------------------------------
# Currencies and climate
# ---------------------------------------------------------------------------

def weekly_fx(daily: pd.DataFrame, fridays: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Friday close of every producer currency as log(value in dollars): a rising number means a stronger currency.

    `daily` holds the quotes as Yahoo gives them; cfg.FX_PAIRS says whether a quote is dollars per unit of the
    currency (orientation +1) or units per dollar (-1), so strength = orientation x log(quote). A week with no quote
    is filled from the week before, once (a holiday).
    """
    daily = daily.sort_index()
    weekly = daily.resample("W-FRI").last().reindex(fridays).ffill(limit=1)
    out = pd.DataFrame(index=fridays)
    for key, (_, orientation) in cfg.FX_PAIRS.items():
        out[key] = orientation * np.log(weekly[key].where(weekly[key] > 0)) if key in weekly else np.nan
    out.index.name = "date"
    return out


def weekly_enso(enso: pd.DataFrame, fridays: pd.DatetimeIndex) -> pd.Series:
    """
    The El Nino / La Nina anomaly usable on each Friday: the latest season whose lagged availability date has passed.

    A season centred on month m covers months m-1 to m+1 and is published in the middle of month m+2; it is used from
    the first day of month m+cfg.ENSO_LAG_MONTHS, so a later revision of the index cannot leak into the past.
    """
    e = enso.copy()
    e["avail"] = [pd.Timestamp(int(y), int(m), 1) + pd.DateOffset(months=cfg.ENSO_LAG_MONTHS)
                  for y, m in zip(e["year"], e["centre_month"])]
    e = e.sort_values("avail")[["avail", "anomaly"]]
    left = pd.DataFrame({"date": _ns(pd.Series(fridays))}).sort_values("date")
    e["avail"] = _ns(e["avail"])
    merged = pd.merge_asof(left, e, left_on="date", right_on="avail", direction="backward")
    return merged.set_index("date")["anomaly"].rename("enso")


# ---------------------------------------------------------------------------
# Data quality report (feeds the data section of the paper)
# ---------------------------------------------------------------------------

def data_quality_report(panel: pd.DataFrame, weather: pd.DataFrame, fx: pd.DataFrame | None = None,
                        enso: pd.Series | None = None) -> pd.DataFrame:
    rows = []
    for asset, d in panel.groupby("asset"):
        price = d.set_index("date")["price"]
        ret = price.pct_change()
        rows.append({
            "item": f"{asset} (price, COT)",
            "first_date": price.first_valid_index().date(),
            "last_date": price.last_valid_index().date(),
            "weeks": int(price.notna().sum()),
            "missing_weeks_pct": round(100 * price.loc[price.first_valid_index():].isna().mean(), 2),
            "stale_cot_weeks_pct": round(100 * d["net_spec_pct"].isna().mean(), 2),
            "largest_abs_weekly_return_pct": round(100 * ret.abs().max(), 1),
            "weeks_abs_return_over_15pct": int((ret.abs() > 0.15).sum()),
        })
    for region, d in weather.groupby("region"):
        rows.append({
            "item": f"{region} (weather)",
            "first_date": d["date"].min().date(), "last_date": d["date"].max().date(),
            "weeks": len(d),
            "missing_weeks_pct": round(100 * d[["precip_mm", "temp_mean"]].isna().any(axis=1).mean(), 2),
        })
    if fx is not None:
        for key in fx:
            x = fx[key]
            rows.append({"item": f"{key} (currency)", "first_date": x.first_valid_index().date() if x.notna().any() else None,
                         "last_date": x.last_valid_index().date() if x.notna().any() else None,
                         "weeks": int(x.notna().sum()),
                         "missing_weeks_pct": round(100 * x.loc[x.first_valid_index():].isna().mean(), 2) if x.notna().any() else 100.0})
    if enso is not None and enso.notna().any():
        rows.append({"item": "El Nino / La Nina index", "first_date": enso.first_valid_index().date(),
                     "last_date": enso.last_valid_index().date(), "weeks": int(enso.notna().sum()),
                     "missing_weeks_pct": round(100 * enso.loc[enso.first_valid_index():].isna().mean(), 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------

def read_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The raw files: prices, positioning, weather (of the chosen source), currencies and El Nino / La Nina."""
    need = ["commodity_prices.csv", "cot_legacy.csv", "fx_daily.csv", "enso_seasonal.csv",
            "weather_daily_nasa.csv" if cfg.WEATHER_SOURCE == "nasa" else "weather_daily.csv"]
    missing = [n for n in need if not (cfg.RAW_DIR / n).exists()]
    if missing:
        raise SystemExit(f"Missing raw data: {missing}. Download it first:  python run.py --stage data")
    prices = pd.read_csv(cfg.RAW_DIR / "commodity_prices.csv", index_col=0, parse_dates=True)
    prices.index.name = "date"
    cot = pd.read_csv(cfg.RAW_DIR / "cot_legacy.csv", parse_dates=["date"])
    weather = pd.read_csv(cfg.RAW_DIR / need[-1], parse_dates=["date"])
    weather = weather[weather["region"].isin(cfg.WEATHER_REGIONS_ALL)]
    fx = pd.read_csv(cfg.RAW_DIR / "fx_daily.csv", index_col=0, parse_dates=True)
    enso = pd.read_csv(cfg.RAW_DIR / "enso_seasonal.csv")
    return prices, cot, weather, fx, enso


def build_panel(save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices_daily, cot, weather_daily, fx_daily, enso = read_raw()

    prices = weekly_prices(prices_daily)
    positioning = aligned_positioning(cot, prices.index)
    long_prices = (prices.stack().rename("price").reset_index()
                   .rename(columns={"level_1": "asset"}))
    long_prices["date"] = _ns(long_prices["date"])
    panel = long_prices.merge(positioning, on=["date", "asset"], how="left")
    panel = panel.sort_values(["asset", "date"]).reset_index(drop=True)

    weather = weekly_weather(weather_daily)
    fx_weekly = weekly_fx(fx_daily, prices.index)
    enso_weekly = weekly_enso(enso, prices.index)

    if save:
        cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
        panel.to_csv(cfg.PROCESSED_DIR / "weekly_panel.csv", index=False)
        weather.to_csv(cfg.PROCESSED_DIR / "weekly_weather.csv", index=False)
        fx_weekly.to_csv(cfg.PROCESSED_DIR / "weekly_fx.csv")
        enso_weekly.to_csv(cfg.PROCESSED_DIR / "weekly_enso.csv")
        report = data_quality_report(panel, weather, fx_weekly, enso_weekly)
        report.to_csv(cfg.TABLE_DIR / "data_quality.csv", index=False)
        print(f"Saved weekly_panel.csv ({len(panel)} rows), weekly_weather.csv ({len(weather)} rows)")
        print(report.to_string(index=False))
    return panel, weather


def check_weather_history() -> None:
    """Stops the command-line run if the raw weather file is too short or lacks the evapotranspiration column."""
    name = "weather_daily_nasa.csv" if cfg.WEATHER_SOURCE == "nasa" else "weather_daily.csv"
    path = cfg.RAW_DIR / name
    if not path.exists():
        raise SystemExit(f"data/raw/{name} not found. Download it first:  python run.py --stage data")
    head = pd.read_csv(path, usecols=lambda c: c in ("date", "et0_mm"), parse_dates=["date"])
    if head["date"].min() > pd.Timestamp(cfg.WEATHER_START_DATE) + pd.Timedelta(days=31):
        raise SystemExit(f"data/raw/{name} starts on {head['date'].min().date()}, but the analysis needs weather from "
                         f"{cfg.WEATHER_START_DATE}.\nRe-download it:  python -m ada.data.data_pull --only "
                         f"{'nasa' if cfg.WEATHER_SOURCE == 'nasa' else 'weather'} --force   (internet needed)")
    if cfg.WEATHER_SOURCE == "era5" and "et0_mm" not in head.columns:
        raise SystemExit("data/raw/weather_daily.csv has no evapotranspiration column (it was pulled by an older "
                         "version).\nRe-download it:  python -m ada.data.data_pull --only weather --force")


if __name__ == "__main__":
    check_weather_history()
    build_panel()
