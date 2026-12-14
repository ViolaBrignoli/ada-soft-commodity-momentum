"""
synthetic.py
============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Generator of fake raw data in the format of the real files, for testing (tests/) and for the power analysis
(studies/power.py).

Makes FAKE raw data in exactly the format of the real raw files (commodity_prices.csv, cot_legacy.csv,
weather_daily.csv, fx_daily.csv, enso_seasonal.csv), so the whole pipeline can be tested without touching the real
data, and without anyone looking at real results before the design is frozen.

Two worlds:

  variant="null"     Prices are a pure random walk, unrelated to the COT, weather and currency series. There is
                     NOTHING to find. Any model that scores clearly above AUC 0.5 here would prove that
                     information leaks from the future into the features.

  variant="planted"  Momentum exists, but a hidden rule decides when it works:
                       * if speculators are crowded in the direction of the trend, the trend reverses instead of
                         continuing;
                       * a weather shock in the direction of the trend makes the drift stronger, a contrary shock
                         makes it weaker;
                       * the price follows the 13-week move of the producer currency.
                     A pipeline that works should find this (crowding, weather and currency features should raise
                     the AUC above prices alone). The hidden rule uses only information that is public at the
                     decision time (the COT report is lagged by one week, the others by one week as well).
                     The El Nino / La Nina series is pure noise in both worlds.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ada import config as cfg

ASSETS = ["cocoa", "coffee", "sugar", "orange_juice", "corn", "wheat", "soybeans"]
REGIONS = {                          # same names as config.WEATHER_REGIONS_ALL
    "ivory_coast_cocoa": "cocoa", "ghana_cocoa": "cocoa", "ecuador_cocoa": "cocoa", "indonesia_cocoa": "cocoa",
    "minas_gerais_coffee": "coffee", "central_highlands_coffee": "coffee", "colombia_coffee": "coffee",
    "centre_south_sugar": "sugar", "maharashtra_sugar": "sugar", "thailand_sugar": "sugar",
    "sao_paulo_orange_juice": "orange_juice", "florida_orange_juice": "orange_juice",
    "iowa_corn": "corn", "nebraska_corn": "corn",
    "kansas_wheat": "wheat", "krasnodar_wheat": "wheat", "france_wheat": "wheat",
    "illinois_soybeans": "soybeans", "mato_grosso_soybeans": "soybeans", "argentina_soybeans": "soybeans",
}
FX_OF_ASSET = {"cocoa": "eur", "coffee": "brl", "sugar": "brl",
               "orange_juice": "brl", "corn": "brl", "wheat": "aud", "soybeans": "brl"}   # the currency that moves the price
FX_START = "2003-12-01"              # Yahoo Finance history of most currency pairs starts here


def _ar1(n, phi, rng):
    x = np.zeros(n)
    eps = rng.normal(size=n) * np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def make_raw_data(out_dir, variant="planted", seed=7, strength=1.0, start="2000-01-01", end="2026-09-01",
                  assets=None):
    """
    Write fake raw files into out_dir/data/raw.
    `strength` scales the planted effect (1.0 = the default world, 0.0 = no effect at all); it is used by the
    power analysis (power.py). `assets` restricts the world to some of the seven assets (and their regions).
    """
    assets = list(assets or ASSETS)
    regions = {r: a for r, a in REGIONS.items() if a in assets}
    return _write_world(out_dir, assets, regions, variant, seed, strength, start, end)


def _write_world(out_dir, assets, regions, variant, seed, strength, start, end):
    rng = np.random.default_rng(seed)
    out = Path(out_dir) / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)

    # Weeks run Saturday to Friday; label = the Friday.
    fridays = pd.date_range("2000-01-07", end, freq="W-FRI")
    n = len(fridays)

    # --- hidden weekly states ---------------------------------------------
    shock = {a: _ar1(n, 0.8, rng) for a in assets}          # weather shock
    crowd = {a: _ar1(n, 0.97, rng) for a in assets}         # speculative crowding (z-like)
    trend = {a: _ar1(n, 0.96, rng) for a in assets}         # slow trend state
    fx_state = {k: _ar1(n, 0.97, rng) for k in cfg.FX_PAIRS}   # slow state of each producer currency

    sigma_w = 0.03                                          # weekly vol (~25% a year)
    weekly_ret = {}
    for a in assets:
        m = np.tanh(trend[a])
        sgn = np.sign(m)
        if variant == "planted":
            crowd_lag = np.r_[0.0, crowd[a][:-1]]            # the COT report is a week old
            reverse = (crowd_lag * sgn) > 1.0
            gate = np.where(reverse, -1.0, 1.0)
            weather_mult = 1 + 0.8 * np.tanh(np.r_[0.0, shock[a][:-1]] * sgn)
            st = fx_state[FX_OF_ASSET[a]]
            move13 = np.r_[np.zeros(14), (st[1:-13] - st[:-14])] if n > 14 else np.zeros(n)   # 13-week move, one week old
            drift = strength * (0.014 * m * gate * weather_mult + 0.004 * np.tanh(2 * move13[:n]))
        else:
            drift = np.zeros(n)
        weekly_ret[a] = drift + sigma_w * rng.normal(size=n)

    # --- daily prices (business days; the weekly return is spread over 5 days) ---
    days = pd.bdate_range(fridays[0] - pd.Timedelta(days=4), fridays[-1])
    prices = pd.DataFrame(index=days, columns=assets, dtype=float)
    for a in assets:
        daily = np.repeat(weekly_ret[a] / 5, 5) + rng.normal(size=5 * n) * 0.002
        daily = daily[: len(days)]
        prices[a] = 100 * np.exp(np.cumsum(daily))
        holes = rng.choice(len(days), size=len(days) // 70, replace=False)   # holidays
        prices.iloc[holes, prices.columns.get_loc(a)] = np.nan
    prices.index.name = "date"
    prices.to_csv(out / "commodity_prices.csv")

    # --- COT: Tuesday reports ---------------------------------------------
    rows = []
    tuesdays = fridays - pd.Timedelta(days=3)
    for a in assets:
        oi = 150_000 * np.exp(0.15 * _ar1(n, 0.98, rng))
        net = 0.08 * crowd[a] + 0.01 * rng.normal(size=n)
        longs = oi * (0.25 + np.clip(net, 0, None))
        shorts = oi * (0.25 + np.clip(-net, 0, None))
        for i in range(n):
            rows.append((tuesdays[i], a.upper(), int(oi[i]), int(longs[i]), int(shorts[i]), a))
    cot = pd.DataFrame(rows, columns=["date", "commodity_name", "open_interest",
                                      "noncomm_long", "noncomm_short", "asset"])
    cot.sort_values(["date", "asset"]).to_csv(out / "cot_legacy.csv", index=False)

    # --- daily weather ------------------------------------------------------
    cal = pd.date_range(start, end, freq="D")
    week_id = np.floor((cal - fridays[0] - pd.Timedelta(days=1)).days / 7).astype(int) + 1   # 0-based week of the Friday label
    week_id = np.clip(week_id, 0, n - 1)
    doy = cal.dayofyear.to_numpy()
    frames = []
    for region, asset in regions.items():
        s = shock[asset][week_id]
        tmean = 24 + 4 * np.sin(2 * np.pi * doy / 365.25) + 1.2 * s + rng.normal(size=len(cal)) * 1.5
        rainy = rng.random(len(cal)) < 0.45
        rain = rainy * rng.exponential(5.0 * np.exp(0.5 * s) * (1 + 0.5 * np.sin(2 * np.pi * doy / 365.25)))
        et0 = np.clip(3.5 + 1.5 * np.sin(2 * np.pi * doy / 365.25) + 0.25 * (tmean - 24) + rng.normal(size=len(cal)) * 0.5, 0.2, None)
        frames.append(pd.DataFrame({
            "date": cal, "region": region, "commodity": asset,
            "temperature_2m_max": tmean + 4, "temperature_2m_min": tmean - 4,
            "temp_mean": tmean, "precip_mm": rain, "et0_mm": et0}))
    pd.concat(frames).sort_values(["date", "region"]).to_csv(out / "weather_daily.csv", index=False)

    # --- currencies: quotes as Yahoo gives them, from December 2003 -------------
    fx_days = pd.bdate_range(FX_START, end)
    fx = pd.DataFrame(index=fx_days)
    wk_index = np.clip(((fx_days - fridays[0]).days // 7).to_numpy(), 0, n - 1)
    for key, (_, orientation) in cfg.FX_PAIRS.items():
        level = 0.25 * fx_state[key][wk_index] + np.cumsum(rng.normal(size=len(fx_days)) * 0.002)
        fx[key] = 1.5 * np.exp(orientation * level)               # strength = orientation x log(quote) = level (up to a constant)
    fx.index.name = "date"
    fx.to_csv(out / "fx_daily.csv")

    # --- El Nino / La Nina: seasonal anomalies, pure noise ----------------------
    months = pd.period_range("1950-01", end, freq="M")
    anomaly = _ar1(len(months), 0.9, rng)
    seasons = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
    pd.DataFrame({"season": [seasons[m.month - 1] for m in months], "year": [m.year for m in months],
                  "centre_month": [m.month for m in months], "anomaly": np.round(anomaly, 2),
                  "source": "synthetic"}).to_csv(out / "enso_seasonal.csv", index=False)
    return out
