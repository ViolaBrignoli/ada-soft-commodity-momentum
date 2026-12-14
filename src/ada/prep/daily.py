"""
daily.py
========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Stage 2: the DAILY version of the dataset, for the analysis with a one-week label (studies/daily.py).

WHY A SECOND DATASET. With weekly rows and a 4-week label, neighbouring labels share three of four weeks, so the
independent information is about a quarter of the row count. More rows from the same weeks cannot fix that. What can
is a shorter label: here every trading day gets a row and the label looks only 5 trading days ahead, so the
number of NON-OVERLAPPING labels per commodity rises from about 340 (4-week windows in 26 years) to about 1,350
(5-day windows). Consecutive daily rows still overlap (4 of 5 days), which is why studies/daily.py reports the
effective sample size and uses a block bootstrap; the rows are many, the evidence is what the effective size says.

THE TRADE AND THE FEATURES ARE THE SAME AS IN THE WEEKLY DATASET (features.py), on a trading-day scale:
  side      sign of the volatility-scaled 52-week (260-trading-day) return
  P         momentum over 20, 65, 130 and 260 trading days (named mom_4, mom_13, mom_26, mom_52 as in the weekly
            data), trailing 130-day volatility
  C         the COT positioning features, computed on the weekly reports; a report (Tuesday) is published on Friday
            after the close and used from the following Tuesday (cfg.DAILY_COT_LAG_DAYS = 7), a day later than
            strictly needed, because a holiday can delay the release
  W, T      weather and climate, and weather in time: the weekly anomalies of features.py (4- and 13-week windows, the
            crop-calendar weights and the 26- and 52-week memory), as known at the last completed Friday
            (they barely move from one day to the next)
  F         currencies: the change over 20 and 65 trading days of the producer currencies, daily
Labels: payoff = side x (log price in 5 trading days - log price now); y = 1 if payoff > 0; t1 = date of that
5th following trading day (used to purge training rows that overlap the test period). The column horizon_rows
tells models.inner_cv how many rows a label spans.

Output: data/processed/dataset_daily.csv   one row per (date, asset)

Run:  PYTHONPATH=src python -m ada.prep.daily
"""

import numpy as np
import pandas as pd

from ada import config as cfg
from ada.prep import features


def _positioning(cot: pd.DataFrame, asset: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """crowd_z, crowd_chg_4 and oi_growth_13 of one asset on every trading day, using only usable COT reports."""
    c = cot[cot["asset"] == asset].sort_values("date").copy()
    c["net_spec_pct"] = (c["noncomm_long"] - c["noncomm_short"]) / c["open_interest"]
    roll = c["net_spec_pct"].rolling(cfg.CROWD_WINDOW, min_periods=cfg.CROWD_MIN_PERIODS)
    c["crowd_z"] = (c["net_spec_pct"] - roll.mean()) / roll.std()
    c["crowd_chg_4"] = c["net_spec_pct"] - c["net_spec_pct"].shift(cfg.CROWD_CHANGE_WEEKS)
    c["oi_growth_13"] = np.log(c["open_interest"]) - np.log(c["open_interest"].shift(cfg.OI_GROWTH_WEEKS))
    c["avail"] = (pd.to_datetime(c["date"]) + pd.Timedelta(days=cfg.DAILY_COT_LAG_DAYS)).astype("datetime64[ns]")
    right = c[["avail", "crowd_z", "crowd_chg_4", "oi_growth_13"]].sort_values("avail")
    left = pd.DataFrame({"date": dates.astype("datetime64[ns]")})
    merged = pd.merge_asof(left, right, left_on="date", right_on="avail", direction="backward",
                           tolerance=pd.Timedelta(days=cfg.COT_MAX_STALENESS_DAYS))
    return merged.drop(columns="avail").set_index("date")


def _currency(fx_daily: pd.DataFrame, asset: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """fx_ret_4 and fx_ret_13 of one asset on every trading day: the 20- and 65-day change in producer-currency value."""
    strength = pd.DataFrame(index=fx_daily.index)
    for key, (_, orientation) in cfg.FX_PAIRS.items():
        if key in fx_daily:
            strength[key] = orientation * np.log(fx_daily[key].where(fx_daily[key] > 0))
    strength = strength.sort_index().ffill(limit=5)
    cols = [k for k in cfg.FX_BY_ASSET[asset] if k in strength]
    out = pd.DataFrame(index=strength.index)
    for weeks, days in cfg.DAILY_FX_DAYS.items():
        out[f"fx_ret_{weeks}"] = (strength[cols] - strength[cols].shift(days)).mean(axis=1, skipna=True)
    left = pd.DataFrame({"date": dates.astype("datetime64[ns]")})
    right = out.reset_index().rename(columns={out.index.name or "index": "date"})
    right["date"] = right["date"].astype("datetime64[ns]")
    merged = pd.merge_asof(left, right.sort_values("date"), on="date", direction="backward",
                           tolerance=pd.Timedelta(days=5))
    return merged.set_index("date")


def _weekly_to_daily(weekly: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Weekly (Friday) features as known on every trading day: the latest Friday on or before that day."""
    right = weekly.reset_index().rename(columns={weekly.index.name or "index": "date"})
    right["date"] = right["date"].astype("datetime64[ns]")
    left = pd.DataFrame({"date": dates.astype("datetime64[ns]")})
    merged = pd.merge_asof(left, right.sort_values("date"), on="date", direction="backward",
                           tolerance=pd.Timedelta(days=6))
    return merged.set_index("date")


def asset_daily(price: pd.Series) -> pd.DataFrame:
    """Price features, side, labels and portfolio inputs of one asset from its daily closes (index = trading days)."""
    price = price.dropna()
    out = pd.DataFrame(index=price.index)
    logp = np.log(price)
    ret1 = logp.diff()
    vol = (ret1.rolling(cfg.DAILY_VOL_DAYS, min_periods=cfg.DAILY_VOL_DAYS).std()
           * np.sqrt(cfg.TRADING_DAYS)).clip(lower=cfg.VOL_FLOOR)
    out["vol_26"] = vol
    for weeks, days in cfg.DAILY_MOM_DAYS.items():
        out[f"mom_{weeks}"] = (logp - logp.shift(days)) / (vol * np.sqrt(days / cfg.TRADING_DAYS))
    out["side"] = np.sign(out[f"mom_{cfg.PRIMARY_LOOKBACK}"])
    h = cfg.DAILY_LABEL_DAYS
    payoff = out["side"] * (logp.shift(-h) - logp)
    scale = vol / np.sqrt(cfg.TRADING_DAYS) * np.sqrt(h)
    out["z_payoff"] = (payoff / scale).clip(-cfg.TARGET_CLIP, cfg.TARGET_CLIP)
    out["y"] = np.where(payoff.notna(), (payoff > 0).astype(float), np.nan)
    out["t1"] = pd.Series(price.index, index=price.index).shift(-h)
    out["ret_next"] = price.shift(-1) / price - 1
    out["price"] = price
    out["horizon_rows"] = h
    return out


def build_daily_dataset(save: bool = True) -> pd.DataFrame:
    """Build the daily dataset from the raw price, COT and currency files and the weekly weather features."""
    prices = pd.read_csv(cfg.RAW_DIR / "commodity_prices.csv", index_col=0, parse_dates=True)
    cot = pd.read_csv(cfg.RAW_DIR / "cot_legacy.csv", parse_dates=["date"])
    fx = pd.read_csv(cfg.RAW_DIR / "fx_daily.csv", index_col=0, parse_dates=True)
    weather = pd.read_csv(cfg.PROCESSED_DIR / "weekly_weather.csv", parse_dates=["date"])
    enso = pd.read_csv(cfg.PROCESSED_DIR / "weekly_enso.csv", index_col=0, parse_dates=True)["enso"]
    wfeat = features.commodity_weather(weather)

    parts = []
    for asset in cfg.ASSETS:
        f = asset_daily(prices[asset])
        f = f[f.index >= pd.Timestamp(cfg.START_DATE)]
        dates = f.index
        f = f.join(_positioning(cot, asset, dates))
        f = f.join(_currency(fx, asset, dates))
        weekly = wfeat[wfeat["asset"] == asset].drop(columns="asset").set_index("date")
        weekly["enso"] = enso.reindex(weekly.index)
        f = f.join(_weekly_to_daily(weekly, dates))
        f["asset"] = asset
        parts.append(f.rename_axis("date").reset_index())
    ds = pd.concat(parts, ignore_index=True)
    ds = features.add_interactions(ds)
    # One common sample for every model and feature set, as in the weekly dataset.
    ds = ds.dropna(subset=cfg.FEATURE_SETS[cfg.SAMPLE_SET] + ["side"])
    ds = ds[ds["side"] != 0].sort_values(["date", "asset"]).set_index(["date", "asset"])
    if save:
        cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        ds.to_csv(cfg.PROCESSED_DIR / "dataset_daily.csv")
        print(f"Saved dataset_daily.csv: {len(ds)} rows ({int(ds['y'].notna().sum())} labelled), "
              f"{ds.index.get_level_values('date').min().date()} to {ds.index.get_level_values('date').max().date()}")
    return ds


def load_daily_dataset() -> pd.DataFrame:
    ds = pd.read_csv(cfg.PROCESSED_DIR / "dataset_daily.csv", parse_dates=["date", "t1"])
    return ds.set_index(["date", "asset"]).sort_index()


if __name__ == "__main__":
    build_daily_dataset()
