"""
features.py
===========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Stage 2: builds, for every (Friday, commodity), the features a decision may
use, the primary momentum trade, and the labels that say how it turned out.

THE TRADE BEING JUDGED (meta-labelling)
  Plain momentum chooses the direction:  side = sign of the 12-month
  (52-week) volatility-scaled return. The models never invent trades; they
  judge whether this momentum trade will make money over the next 4 weeks.
  The idea of separating "which side" from "how much to trust it" is
  meta-labelling (Lopez de Prado, Advances in Financial Machine Learning,
  2018, ch. 3); the implementation here is my own.

FEATURES (all known at the Friday close)
  P  price:       volatility-scaled momentum over 4/13/26/52 weeks, trailing
                  volatility, and momentum measured in the trade's direction.
  C  positioning: z-score of net speculative positions (share of open
                  interest) against its own 3-year history, its 4-week
                  change, open-interest growth.
  W  weather and climate: anomalies of rain, temperature and the water balance (rain minus evapotranspiration) in
                  the growing regions, and of the number of frost and heat days, against a climatology built ONLY
                  from earlier years, over 4 and 13 weeks; plus the El Nino / La Nina index.
  T  weather in time: the same weather seen with the calendar and with memory. (i) Crop calendar: each 13-week anomaly
                  weighted by the share of its window that falls in the critical months of the region
                  (config.CROP_CALENDAR), so a frost counts in the coffee frost season and not in January.
                  (ii) Memory: rain and water-balance anomalies over 26 and 52 weeks, because a dry spell works on
                  a crop over months while the label looks 4 weeks ahead.
  F  currencies:  the 4- and 13-week change in the value (in dollars) of the currencies of the producing
                  countries, averaged over the currencies listed for each commodity in config.FX_BY_ASSET.
  Every feature X also appears as dir_X = side * X, i.e. "in the direction
  of the trend": crowding in the direction of the trend is a different
  story from crowding against it, and linear models cannot find that
  interaction by themselves.

LABELS
  payoff   = side * (log price in 4 weeks - log price now)
  z_payoff = payoff divided by its expected standard deviation (clipped),
             used as a regression target
  y        = 1 if payoff > 0, else 0 (classification target)
  t1       = date the label is fully known (date + 4 weeks): used to purge
             training rows that overlap the test period.

Output: data/processed/dataset.csv          (one row per date and asset: the pre-registered trade,
                                              momentum sign over PRIMARY_LOOKBACK = 52 weeks)
        data/processed/dataset_stacked.csv  (one row per date, asset and lookback in STACK_LOOKBACKS:
                                              the same trade judged under 13-, 26- and 52-week
                                              momentum, used only to TRAIN models in stacking.py)

Run:  PYTHONPATH=src python -m ada.prep.features
"""

import numpy as np
import pandas as pd

from ada import config as cfg


# ---------------------------------------------------------------------------
# Weather anomalies
# ---------------------------------------------------------------------------

def region_anomalies(weather: pd.DataFrame) -> pd.DataFrame:
    """
    Weekly z-scores of rain and temperature for each region.

    The "normal" for a calendar week is the mean and standard deviation of
    the SAME week in EARLIER YEARS only (expanding window, shifted by one
    observation), and needs at least WEATHER_MIN_YEARS years. Using all years
    would let the future leak into the present. Rain is square-rooted first
    because weekly rainfall is strongly skewed.
    """
    parts = []
    for region, d in weather.groupby("region"):
        d = d.sort_values("date").copy()
        d["woy"] = d["date"].dt.isocalendar().week.astype(int).clip(upper=52)
        d["sqrt_precip"] = np.sqrt(d["precip_mm"].clip(lower=0))
        for var, out in (("sqrt_precip", "precip_z"), ("temp_mean", "temp_z")):
            grouped = d.groupby("woy")[var]
            mean_prev = grouped.transform(
                lambda s: s.expanding(min_periods=cfg.WEATHER_MIN_YEARS).mean().shift(1))
            std_prev = grouped.transform(
                lambda s: s.expanding(min_periods=cfg.WEATHER_MIN_YEARS).std().shift(1))
            d[out] = (d[var] - mean_prev) / std_prev
        parts.append(d[["date", "region", "commodity", "precip_z", "temp_z"]])
    return pd.concat(parts, ignore_index=True)


def _window_z(x: pd.Series, floor: float) -> pd.Series:
    """
    Anomaly of a weekly-window statistic: its z-score against the SAME calendar window in EARLIER years only.

    `x` is indexed by Friday. The mean and standard deviation of the same ISO week in earlier years are expanding
    statistics shifted by one year (at least cfg.WEATHER_MIN_YEARS years); the standard deviation is floored at
    `floor` (in the units of x) so a region that never varied in earlier years does not give an infinite anomaly,
    and z is clipped to +-cfg.ANOMALY_CLIP.
    """
    woy = pd.Series(x.index.isocalendar().week.to_numpy().astype(int), index=x.index).clip(upper=52)
    grouped = x.groupby(woy)
    mean_prev = grouped.transform(lambda s: s.expanding(min_periods=cfg.WEATHER_MIN_YEARS).mean().shift(1))
    std_prev = grouped.transform(lambda s: s.expanding(min_periods=cfg.WEATHER_MIN_YEARS).std().shift(1))
    return ((x - mean_prev) / std_prev.clip(lower=floor)).clip(-cfg.ANOMALY_CLIP, cfg.ANOMALY_CLIP)


def region_window_anomalies(weather: pd.DataFrame) -> pd.DataFrame:
    """
    Window anomalies of every region: rain, water balance (ERA5 only), frost days and heat days.

      precip_z_w   square root of the rain total of the last w weeks (4 and 13); the square root because totals are
                   skewed, and standardising the TOTAL instead of averaging weekly z-scores matters in a dry season:
                   if every earlier year had exactly zero rain in a calendar week, that week's own z-score is 0/0.
      water_z_w    rain minus evapotranspiration over the last w weeks: a standard drought measure (a deficit is
                   negative); missing for weather sources without evapotranspiration.
      frost_z_13   number of frost days in the last 13 weeks; heat_z_13 the same for heat-stress days.
      precip_z_w, water_z_w for w = 26 and 52 (cfg.MEMORY_WINDOWS): the memory of rain and of the water balance.

    Weeks missing from the weather file stay NaN, so a window that contains one is undefined, never bridged.
    """
    with_water = "water_z_4" in cfg.WEATHER_LEVEL
    k = cfg.EXTREME_WINDOW
    parts = []
    for region, d in weather.groupby("region"):
        d = d.sort_values("date").set_index("date").asfreq("W-FRI")
        out = pd.DataFrame(index=d.index)
        rain = d["precip_mm"].clip(lower=0)
        for w in cfg.WEATHER_WINDOWS:
            out[f"precip_z_{w}"] = _window_z(np.sqrt(rain.rolling(w, min_periods=w).sum()), cfg.PRECIP_STD_FLOOR)
            if with_water:
                out[f"water_z_{w}"] = _window_z(d["water_mm"].rolling(w, min_periods=w).sum(), cfg.WATER_STD_FLOOR)
        for w in cfg.MEMORY_WINDOWS:           # memory: the same anomalies over 26 and 52 weeks
            out[f"precip_z_{w}"] = _window_z(np.sqrt(rain.rolling(w, min_periods=w).sum()), cfg.PRECIP_STD_FLOOR)
            if with_water:
                out[f"water_z_{w}"] = _window_z(d["water_mm"].rolling(w, min_periods=w).sum(), cfg.WATER_STD_FLOOR)
        out[f"frost_z_{k}"] = _window_z(d["frost_days"].rolling(k, min_periods=k).sum(), cfg.EXTREME_STD_FLOOR)
        out[f"heat_z_{k}"] = _window_z(d["heat_days"].rolling(k, min_periods=k).sum(), cfg.EXTREME_STD_FLOOR)
        out["region"] = region
        out["commodity"] = weather.loc[weather["region"] == region, "commodity"].iloc[0]
        parts.append(out.rename_axis("date").reset_index())
    return pd.concat(parts, ignore_index=True)


def season_share(dates: pd.DatetimeIndex, months: tuple, window: int) -> pd.Series:
    """
    Share of the last `window` weeks (this Friday included) whose Friday falls in `months`: 1 when the whole window lies in
    the season, 0 when none of it does. Only dates up to the Friday itself are used, so it is known on that Friday.
    `dates` must be a regular weekly index. An empty `months` (no documented risk) gives 0 throughout.
    """
    in_season = pd.Series(np.isin(dates.month, list(months)).astype(float), index=dates)
    return in_season.rolling(window, min_periods=window).mean()


def region_timing_features(weather: pd.DataFrame, anomalies: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """
    The crop-calendar features of every region: each 13-week anomaly times the share of its window in the critical season.

      precip_s_13, temp_s_13, water_s_13 (ERA5 only), heat_s_13   weighted by the GROWTH months of the region
      frost_s_13                                                  weighted by the FROST months of the region

    The months come from config.CROP_CALENDAR. A region the calendar does not know gets a share of 0 (the features are
    0, never undefined); the configuration test checks that every feature region has an entry. The 13-week temperature
    anomaly is the mean of the weekly z-scores, as in commodity_weather, here taken per region before the weighting.
    """
    k = cfg.SEASON_WINDOW
    temp = anomalies.pivot(index="date", columns="region", values="temp_z")
    parts = []
    for region, w in windows.groupby("region"):
        w = w.set_index("date").sort_index()
        calendar = cfg.CROP_CALENDAR.get(region, {"growth": (), "frost": ()})
        growth = season_share(w.index, calendar["growth"], k)
        cold = season_share(w.index, calendar["frost"], k)
        t13 = temp[region].reindex(w.index).rolling(k, min_periods=k).mean() if region in temp else pd.Series(np.nan, index=w.index)
        out = pd.DataFrame(index=w.index)
        out[f"precip_s_{k}"] = w[f"precip_z_{k}"] * growth
        out[f"temp_s_{k}"] = t13 * growth
        if f"water_z_{k}" in w:
            out[f"water_s_{k}"] = w[f"water_z_{k}"] * growth
        out[f"frost_s_{k}"] = w[f"frost_z_{k}"] * cold
        out[f"heat_s_{k}"] = w[f"heat_z_{k}"] * growth
        out["region"] = region
        out["commodity"] = w["commodity"].iloc[0]
        parts.append(out.rename_axis("date").reset_index())
    return pd.concat(parts, ignore_index=True)


def commodity_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """
    Weather features of each commodity: the anomalies of its feature regions, averaged over the regions.

    Temperature: weekly z-scores averaged over the 4- and 13-week windows. Everything else: see
    region_window_anomalies (W and the memory part of T) and region_timing_features (the crop-calendar part of T).
    Regions that the configuration knows but that are not features of this universe (the extra regions of the regional
    analysis) are dropped; regions the configuration does not know are left alone.
    """
    known_not_feature = set(cfg.WEATHER_REGIONS_ALL) - set(cfg.FEATURE_REGIONS)
    weather = weather[~weather["region"].isin(known_not_feature)]
    anomalies = region_anomalies(weather)
    weekly = (anomalies.groupby(["commodity", "date"])[["precip_z", "temp_z"]]
              .mean().reset_index().sort_values(["commodity", "date"]))
    window_cols = [c for c in cfg.WEATHER_LEVEL + cfg.MEMORY_LEVEL if c.split("_z_")[0] in ("precip", "water", "frost", "heat")]
    region_windows = region_window_anomalies(weather)
    region_timing = region_timing_features(weather, anomalies, region_windows)
    region_all = region_windows.merge(region_timing.drop(columns="commodity"), on=["region", "date"], how="left")
    windows = region_all.groupby(["commodity", "date"])[window_cols + cfg.TIMING_LEVEL].mean()
    out = []
    for commodity, d in weekly.groupby("commodity"):
        d = d.set_index("date")
        feats = pd.DataFrame(index=d.index)
        for w in cfg.WEATHER_WINDOWS:
            feats[f"temp_z_{w}"] = d["temp_z"].rolling(w, min_periods=w).mean()
        for col in window_cols + cfg.TIMING_LEVEL:
            feats[col] = windows.loc[commodity][col].reindex(feats.index)
        feats["asset"] = commodity
        out.append(feats.reset_index())
    return pd.concat(out, ignore_index=True)


def currency_features(fx: pd.DataFrame, asset: str) -> pd.DataFrame:
    """
    Producer-currency moves of one commodity: the change over 4 and 13 weeks in the value (in dollars) of each currency
    listed for it in cfg.FX_BY_ASSET, averaged over those currencies that have data. `fx` is indexed by Friday and
    holds log values (rising = stronger currency); a window that reaches before a currency's history is undefined.
    """
    cols = [c for c in cfg.FX_BY_ASSET[asset] if c in fx]
    out = pd.DataFrame(index=fx.index)
    for w in cfg.FX_WINDOWS:
        change = fx[cols] - fx[cols].shift(w)
        out[f"fx_ret_{w}"] = change.mean(axis=1, skipna=True)
    return out


# ---------------------------------------------------------------------------
# Per-asset features and labels
# ---------------------------------------------------------------------------

def asset_features(d: pd.DataFrame, lookback: int = cfg.PRIMARY_LOOKBACK) -> pd.DataFrame:
    """
    Features and labels for one asset. `d` is indexed by Friday, sorted.

    `lookback` (weeks) decides the side of the trade: sign of the volatility-scaled return over that
    window. The default, 52, is the pre-registered trade. Every feature except the side and what
    depends on it (the dir_ features and the labels) is identical for every lookback.
    """
    out = pd.DataFrame(index=d.index)
    logp = np.log(d["price"])
    ret1 = logp.diff()

    # --- prices ---
    vol = (ret1.rolling(cfg.VOL_WINDOW, min_periods=cfg.VOL_WINDOW).std()
           * np.sqrt(cfg.WEEKS_PER_YEAR)).clip(lower=cfg.VOL_FLOOR)
    out["vol_26"] = vol
    for h in cfg.MOM_HORIZONS:
        # Momentum in units of its own expected size, so assets are comparable.
        out[f"mom_{h}"] = (logp - logp.shift(h)) / (vol * np.sqrt(h / cfg.WEEKS_PER_YEAR))
    out["side"] = np.sign(out[f"mom_{lookback}"])

    # --- positioning ---
    x = d["net_spec_pct"]
    roll = x.rolling(cfg.CROWD_WINDOW, min_periods=cfg.CROWD_MIN_PERIODS)
    out["crowd_z"] = (x - roll.mean()) / roll.std()
    out["crowd_chg_4"] = x - x.shift(cfg.CROWD_CHANGE_WEEKS)
    oi = d["open_interest"]
    out["oi_growth_13"] = np.log(oi) - np.log(oi.shift(cfg.OI_GROWTH_WEEKS))

    # --- labels and portfolio inputs ---
    fwd = logp.shift(-cfg.LABEL_HORIZON) - logp
    payoff = out["side"] * fwd
    scale = vol / np.sqrt(cfg.WEEKS_PER_YEAR) * np.sqrt(cfg.LABEL_HORIZON)
    out["z_payoff"] = (payoff / scale).clip(-cfg.TARGET_CLIP, cfg.TARGET_CLIP)
    out["y"] = np.where(payoff.notna(), (payoff > 0).astype(float), np.nan)
    out["t1"] = out.index + pd.Timedelta(weeks=cfg.LABEL_HORIZON)
    out["ret_next"] = d["price"].shift(-1) / d["price"] - 1      # simple return of the next week
    out["price"] = d["price"]
    return out


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """dir_X = side * X, for the features where direction matters (cfg.DIRECTION_BASES)."""
    for base in cfg.DIRECTION_BASES:
        df["dir_" + base] = df["side"] * df[base]
    return df


# ---------------------------------------------------------------------------

def _assemble(lookbacks: tuple, stacked: bool) -> pd.DataFrame:
    """Merge panel and weather, build features for each lookback, and keep one common sample."""
    panel = pd.read_csv(cfg.PROCESSED_DIR / "weekly_panel.csv", parse_dates=["date", "report_date"])
    weather = pd.read_csv(cfg.PROCESSED_DIR / "weekly_weather.csv", parse_dates=["date"])
    fx = pd.read_csv(cfg.PROCESSED_DIR / "weekly_fx.csv", index_col=0, parse_dates=True)
    enso = pd.read_csv(cfg.PROCESSED_DIR / "weekly_enso.csv", index_col=0, parse_dates=True)["enso"]
    wfeat = commodity_weather(weather)

    parts = []
    for lookback in lookbacks:
        for asset, d in panel.groupby("asset"):
            d = d.set_index("date").sort_index()
            f = asset_features(d, lookback)
            f["asset"] = asset
            f["enso"] = enso.reindex(f.index)
            f = f.join(currency_features(fx, asset).reindex(f.index))
            f = f.reset_index().merge(
                wfeat[wfeat["asset"] == asset].drop(columns="asset"), on="date", how="left")
            if stacked:
                f["signal"] = lookback
                f["lookback_yrs"] = lookback / cfg.WEEKS_PER_YEAR
                f["base_asset"] = asset
                f["asset"] = f"{asset}|{lookback}"       # one time series per (asset, lookback)
            parts.append(f)
    ds = pd.concat(parts, ignore_index=True)
    ds = add_interactions(ds)

    # ONE common sample for every model and every feature set: a row is kept
    # only if all features exist. Otherwise the ablation would compare
    # feature sets on different rows, which is not a fair comparison.
    needed = cfg.FEATURE_SETS[cfg.SAMPLE_SET] + ["side"]
    ds = ds.dropna(subset=needed)
    ds = ds[ds["side"] != 0]
    return ds.sort_values(["date", "asset"]).set_index(["date", "asset"])


def build_dataset(save: bool = True) -> pd.DataFrame:
    """The pre-registered trade: one row per (Friday, commodity), side = sign of the 52-week momentum."""
    ds = _assemble((cfg.PRIMARY_LOOKBACK,), stacked=False)
    if save:
        cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        ds.to_csv(cfg.PROCESSED_DIR / "dataset.csv")
        labelled = ds["y"].notna().sum()
        print(f"Saved dataset.csv: {len(ds)} rows ({labelled} labelled), "
              f"{ds.index.get_level_values('date').min().date()} to "
              f"{ds.index.get_level_values('date').max().date()}")
    return ds


def build_stacked_dataset(save: bool = True) -> pd.DataFrame:
    """
    The same trade under each lookback in cfg.STACK_LOOKBACKS: one row per (Friday, commodity, lookback).

    The index level "asset" is "cocoa|26" and so on, one time series per (commodity, lookback), so the
    validation and model code (which only know "date" and "asset") run on it unchanged. The columns
    `signal` (lookback in weeks), `base_asset` and `lookback_yrs` identify the row. The rows with
    signal == PRIMARY_LOOKBACK are exactly the rows of dataset.csv.
    """
    ds = _assemble(tuple(cfg.STACK_LOOKBACKS), stacked=True)
    if save:
        cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        ds.to_csv(cfg.PROCESSED_DIR / "dataset_stacked.csv")
        print(f"Saved dataset_stacked.csv: {len(ds)} rows ({ds['y'].notna().sum()} labelled), "
              f"lookbacks {list(cfg.STACK_LOOKBACKS)} weeks")
    return ds


def load_dataset() -> pd.DataFrame:
    ds = pd.read_csv(cfg.PROCESSED_DIR / "dataset.csv", parse_dates=["date", "t1"])
    return ds.set_index(["date", "asset"]).sort_index()


def load_stacked_dataset() -> pd.DataFrame:
    ds = pd.read_csv(cfg.PROCESSED_DIR / "dataset_stacked.csv", parse_dates=["date", "t1"])
    return ds.set_index(["date", "asset"]).sort_index()


if __name__ == "__main__":
    build_dataset()
    build_stacked_dataset()
