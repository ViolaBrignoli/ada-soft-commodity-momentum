"""
data_pull.py
============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Stage 1 of the pipeline: gets ALL raw data onto disk, from this one script.

The project asks when a price trend in agricultural futures continues or breaks, and whether weather, speculator
crowding and the currencies of the producing countries tell the two cases apart. That needs six free, public sources:

  1. PRICES      daily front-month futures prices of seven commodities (Yahoo Finance, `yfinance`).
  2. POSITIONING weekly CFTC Commitment of Traders, Legacy Futures-Only report (CFTC public Socrata API).
                 Measures how one-sided speculators are.
  3. WEATHER     daily temperature, rain and evapotranspiration in 20 growing regions (Open-Meteo Historical Weather
                 API, ERA5 reanalysis). A free proxy for supply shocks such as drought, frost and heat.
  4. WEATHER 2   the same regions from NASA POWER (MERRA-2 reanalysis, rain and temperature only): a robustness check.
  5. CURRENCIES  daily exchange rates of the producing countries (Yahoo Finance).
  6. CLIMATE     the El Nino / La Nina index (NOAA Climate Prediction Center), seasonal values.

Nothing downstream touches the network. This is the only script that does, so every later stage can be re-run offline.
A file that is already complete (all assets, regions and columns present) is NOT downloaded again; --force does it.

Run (from the project folder, or through `python run.py`):
    PYTHONPATH=src python -m ada.data.data_pull                  # everything that is missing
    PYTHONPATH=src python -m ada.data.data_pull --only fx enso   # chosen sources: prices cot weather nasa fx enso
    PYTHONPATH=src python -m ada.data.data_pull --force          # download everything again

Output (data/raw/):
    commodity_prices.csv  cot_legacy.csv  weather_daily.csv  weather_daily_nasa.csv  fx_daily.csv  enso_seasonal.csv

Data terms (repeated in the README, requirement 4.15):
  * Yahoo Finance data is subject to Yahoo's terms of use (personal use).
  * CFTC COT data is published by a US government agency for public use.
  * NOAA CPC ENSO indices are public data of a US government agency.
  * NASA POWER: free and open (NASA Langley Research Center POWER project, MERRA-2 based); cite NASA POWER
    and MERRA-2 (Gelaro et al., 2017) and follow https://power.larc.nasa.gov/ for the acknowledgement wording.
  * Open-Meteo: the free API is for non-commercial use only; cite Open-Meteo and the Copernicus ERA5 dataset, and check
    the licence page https://open-meteo.com/en/licence for the exact attribution wording.
"""

import argparse
import time

import numpy as np
import pandas as pd
import requests

from ada import config as cfg


# ---------------------------------------------------------------------------
# 1. Prices (Yahoo Finance)
# ---------------------------------------------------------------------------

def download_close(tickers: dict[str, str], retries: int = 3, pause: float = 5.0) -> pd.DataFrame:
    """
    Daily closes from Yahoo Finance, one column per name in `tickers` ({yahoo ticker: name}).

    Yahoo sometimes drops a ticker from a bulk request ("possibly delisted") although it exists, so every ticker that
    is missing or empty is asked for again on its own, up to `retries` times. If one is still missing the download
    stops with a message naming it: a series is never silently left out.
    """
    import yfinance as yf

    def fetch(symbols):
        data = yf.download(list(symbols), start=cfg.START_DATE, end=cfg.END_DATE, auto_adjust=False, progress=False)
        close = data["Close"]
        if isinstance(close, pd.Series):                     # a single ticker may come back as a Series
            close = close.to_frame(list(symbols)[0])
        return close

    frames = fetch(tickers)
    for attempt in range(1, retries + 1):
        missing = [t for t in tickers if t not in frames.columns or frames[t].notna().sum() == 0]
        if not missing:
            break
        print(f"  Yahoo returned no data for {missing}; asking again on its own (attempt {attempt} of {retries}) ...")
        time.sleep(pause)
        for t in missing:
            try:
                one = fetch([t])
            except Exception as err:                         # noqa: BLE001  (network hiccup: try again)
                print(f"    {t}: {err}")
                continue
            if t in one.columns and one[t].notna().sum() > 0:
                frames[t] = one[t]
    missing = [t for t in tickers if t not in frames.columns or frames[t].notna().sum() == 0]
    if missing:
        raise SystemExit(f"No Yahoo Finance data for {missing} after {retries} attempts. Wait a few minutes and run "
                         f"`python run.py --stage data` again; if it persists, send me the message.")
    return frames[list(tickers)].rename(columns=tickers)


def pull_prices() -> pd.DataFrame:
    """Download daily front-month futures close prices of all seven commodities."""
    tickers = {**cfg.TICKERS, **cfg.TICKERS_EXT}
    assets = cfg.SOFTS + cfg.EXTENSION_ASSETS
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Pulling prices (Yahoo Finance) ...")
    prices = download_close(tickers)[assets]
    prices = prices.dropna(how="all")
    prices.index.name = "date"

    out_path = cfg.RAW_DIR / "commodity_prices.csv"
    prices.to_csv(out_path)
    print(f"  Saved {out_path}  ({prices.shape[0]} rows)")
    for asset in assets:
        print(f"    {asset}: first price {prices[asset].first_valid_index().date()}")
    return prices


# ---------------------------------------------------------------------------
# 2. Positioning (CFTC Commitment of Traders)
# ---------------------------------------------------------------------------

def _pull_one_commodity(asset: str, name_fragment: str) -> pd.DataFrame:
    """
    Query the CFTC Socrata API for one commodity.

    One commodity per query makes each row count and date range easy to
    check on its own, and a problem with one cannot silently affect the
    others. The match is a case-insensitive CONTAINS on a short fragment,
    because the CFTC naming is not consistent across 26 years of reports.
    """
    params = {
        "$where": (
            f"upper(commodity_name) like '%{name_fragment.upper()}%' "
            f"AND report_date_as_yyyy_mm_dd >= '{cfg.START_DATE}' "
            f"AND report_date_as_yyyy_mm_dd <= '{cfg.END_DATE}'"
        ),
        "$limit": 5000,
    }
    resp = requests.get(cfg.COT_URL, params=params, timeout=60)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())

    if df.empty:
        # Fail loudly: an empty result passing silently is exactly the bug
        # the exact-match version of this query had.
        raise RuntimeError(
            f"No COT rows returned for '{asset}' (fragment '{name_fragment}'). "
            f"List the current names with {cfg.COT_URL}?$select=distinct commodity_name"
        )
    df["asset"] = asset
    return df


def _pull_one_by_contract_code(asset: str, code: str) -> pd.DataFrame:
    """
    Extension assets: query the CFTC API by contract-market code (one market, no name matching).

    The market names that come back are printed, so a wrong code is visible at once.
    """
    params = {
        "$where": (f"cftc_contract_market_code = '{code}' "
                   f"AND report_date_as_yyyy_mm_dd >= '{cfg.START_DATE}' "
                   f"AND report_date_as_yyyy_mm_dd <= '{cfg.END_DATE}'"),
        "$limit": 5000,
    }
    resp = requests.get(cfg.COT_URL, params=params, timeout=60)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())
    if df.empty:
        raise RuntimeError(f"No COT rows for '{asset}' with contract code {code}. Check the code on "
                           f"https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm")
    df["asset"] = asset
    names = sorted(df["market_and_exchange_names"].dropna().unique()) if "market_and_exchange_names" in df else []
    print(f"  {asset}: code {code}, {len(df)} reports, market name(s): {names}")
    return df


def pull_cot() -> pd.DataFrame:
    """Download weekly Legacy Futures-Only COT reports: the three softs by name fragment, the others by contract code."""
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Pulling positioning (CFTC Commitment of Traders) ...")
    specs = ([(a, f, _pull_one_commodity) for a, f in cfg.COT_NAME_FRAGMENTS.items()]
             + [(a, c, _pull_one_by_contract_code) for a, c in cfg.COT_CONTRACT_CODES.items()])
    wanted = cfg.SOFTS + cfg.EXTENSION_ASSETS
    frames = []
    for asset, selector, puller in specs:
        df = puller(asset, selector)
        if len(df) < cfg.MIN_EXPECTED_COT_ROWS:
            print(f"  WARNING: only {len(df)} rows for {asset} (expected ~1,395). "
                  "Check before moving on to cleaning.")
        frames.append(df)
    cot = pd.concat(frames, ignore_index=True)

    # Occasionally a second, much smaller contract shares a commodity_name.
    # In the data pulled for this project it happened for sugar in 2000-2003
    # only: 27 weeks had two rows, and the second contract held about 6-12%
    # of the open interest (median 7%), with speculative positions that were
    # zero in about half of those weeks and tiny in the rest. Averaging it
    # into the real market would dilute the positioning signal, so for each
    # (date, asset) the row with the larger open interest is kept, i.e. the
    # contract that is actually traded. Market and contract-code columns are
    # kept in the output, when the API provides them, for traceability.
    cot["open_interest_all"] = pd.to_numeric(cot["open_interest_all"], errors="coerce")
    before = len(cot)
    cot = (cot.sort_values("open_interest_all", ascending=False)
              .drop_duplicates(subset=["report_date_as_yyyy_mm_dd", "asset"], keep="first"))
    if before - len(cot):
        print(f"  Dropped {before - len(cot)} duplicate-date rows "
              "(kept the larger-open-interest contract each time).")

    # Keep what the project needs, with clear names:
    #   open_interest      total contracts outstanding
    #   noncomm_long/short non-commercial ("speculative") positions, the
    #                      basis of the crowding signal
    keep = {
        "report_date_as_yyyy_mm_dd": "date",
        "commodity_name": "commodity_name",
        "market_and_exchange_names": "market_and_exchange_names",
        "cftc_contract_market_code": "cftc_contract_market_code",
        "open_interest_all": "open_interest",
        "noncomm_positions_long_all": "noncomm_long",
        "noncomm_positions_short_all": "noncomm_short",
        "asset": "asset",
    }
    cot = cot[[c for c in keep if c in cot.columns]].rename(columns=keep)
    cot["date"] = pd.to_datetime(cot["date"])
    for col in ["open_interest", "noncomm_long", "noncomm_short"]:
        cot[col] = pd.to_numeric(cot[col], errors="coerce")

    # Chronological order puts all the commodities side by side from the
    # first row, which is easier to spot-check than one block per commodity.
    cot = cot.sort_values(["date", "asset"]).reset_index(drop=True)

    out_path = cfg.RAW_DIR / "cot_legacy.csv"
    cot.to_csv(out_path, index=False)
    print(f"  Saved {out_path}  ({len(cot)} rows)")

    missing = set(wanted) - set(cot["asset"].unique())
    if missing:
        raise RuntimeError(f"These commodities never made it into the COT file: {missing}")
    return cot


# ---------------------------------------------------------------------------
# 3. Weather (Open-Meteo / ERA5)
# ---------------------------------------------------------------------------
# Why weather: a trend backed by a real supply shock (drought, frost, heavy
# rain in a growing region) is economically "justified" and may last. A trend
# driven only by crowded positioning has no such support and is more
# fragile. Weather anomalies are the free, public proxy for the supply side.
#
# Limitations to state in the paper: ERA5 is the weather that actually
# happened, while traders react to forecasts, so it is a noisy proxy; and one
# grid point per region is a crude stand-in for a whole growing area.

def _date_chunks(start: str, end: str, years: int):
    """Split [start, end] into consecutive blocks of `years` calendar years."""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    chunk_start = start_ts
    while chunk_start <= end_ts:
        chunk_end = min(chunk_start + pd.DateOffset(years=years) - pd.Timedelta(days=1), end_ts)
        yield chunk_start.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        chunk_start = chunk_end + pd.Timedelta(days=1)


def _request_weather_block(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Download one block of daily weather, retrying with a growing wait on failure."""
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "daily": cfg.WEATHER_DAILY_VARS, "timezone": "UTC"}
    problem = "no attempt made"
    for attempt in range(1, cfg.WEATHER_MAX_RETRIES + 1):
        try:
            resp = requests.get(cfg.WEATHER_URL, params=params, timeout=120)
            if resp.status_code == 200:
                return pd.DataFrame(resp.json()["daily"])
            problem = f"HTTP {resp.status_code}: {resp.text[:300]}"
        except requests.RequestException as exc:   # timeouts, dropped connections
            problem = f"{type(exc).__name__}: {exc}"
        wait = 20 * attempt
        print(f"    Problem for {start} to {end} ({problem[:80]}); retrying in {wait}s "
              f"(attempt {attempt}/{cfg.WEATHER_MAX_RETRIES})")
        time.sleep(wait)
    raise RuntimeError(f"Open-Meteo kept failing for lat={lat}, lon={lon}, {start} to {end}. "
                       f"Last problem: {problem}")


def _pull_one_region(region: str, commodity: str, lat: float, lon: float) -> pd.DataFrame:
    blocks = []
    for start, end in _date_chunks(cfg.WEATHER_START_DATE, cfg.END_DATE, cfg.WEATHER_CHUNK_YEARS):
        blocks.append(_request_weather_block(lat, lon, start, end))
        time.sleep(cfg.WEATHER_PAUSE_SECONDS)

    df = pd.concat(blocks, ignore_index=True).rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    # Mean temperature is built from the daily max and min, so the script
    # does not depend on one specific variable name in the API.
    df["temp_mean"] = (df["temperature_2m_max"] + df["temperature_2m_min"]) / 2
    df = df.rename(columns={"precipitation_sum": "precip_mm", "et0_fao_evapotranspiration": "et0_mm"})
    df["region"] = region
    df["commodity"] = commodity

    n_missing = int(df[["temp_mean", "precip_mm", "et0_mm"]].isna().any(axis=1).sum())
    flag = "OK" if len(df) >= cfg.MIN_EXPECTED_WEATHER_DAYS else "WARNING: fewer days than expected"
    print(f"  {region}: {len(df)} days, {n_missing} with missing values  [{flag}]")
    return df[["date", "region", "commodity", "temperature_2m_max", "temperature_2m_min",
               "temp_mean", "precip_mm", "et0_mm"]]


def pull_weather() -> pd.DataFrame:
    """
    Download daily weather for all 20 growing regions (the free service throttles; allow one to two hours).

    The history starts in cfg.WEATHER_START_DATE (1995), earlier than prices and positioning
    (2000), because a weather anomaly needs five earlier years of the same calendar week.
    """
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Pulling weather (Open-Meteo / ERA5) ...")
    frames = [_pull_one_region(name, *vals) for name, vals in cfg.WEATHER_REGIONS_ALL.items()]
    weather = pd.concat(frames, ignore_index=True).sort_values(["date", "region"])

    out_path = cfg.RAW_DIR / "weather_daily.csv"
    weather.to_csv(out_path, index=False)
    print(f"  Saved {out_path}  ({len(weather)} rows, {weather['region'].nunique()} regions)")
    return weather


# ---------------------------------------------------------------------------
# 3b. Weather from a second source (NASA POWER): robustness check
# ---------------------------------------------------------------------------
# The question: is any finding an artefact of one reanalysis? NASA POWER (MERRA-2 based, about 50 km) and
# ERA5 (about 25 km) are built independently, so agreement between them is evidence that the weather signal
# is real and disagreement is evidence that the signal is noise from the data product.

def parse_nasa_response(payload: dict) -> pd.DataFrame:
    """NASA POWER JSON -> daily frame; the fill value -999 becomes missing."""
    par = payload["properties"]["parameter"]
    df = pd.DataFrame({k: pd.Series(v) for k, v in par.items()})
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.replace(cfg.NASA_FILL_VALUE, np.nan).rename_axis("date").reset_index()
    return df


def _request_nasa_block(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {"parameters": cfg.NASA_PARAMETERS, "community": "AG", "latitude": lat, "longitude": lon,
              "start": start.replace("-", ""), "end": end.replace("-", ""), "format": "JSON"}
    problem = "no attempt made"
    for attempt in range(1, cfg.WEATHER_MAX_RETRIES + 1):
        try:
            resp = requests.get(cfg.NASA_URL, params=params, timeout=180)
            if resp.status_code == 200:
                return parse_nasa_response(resp.json())
            problem = f"HTTP {resp.status_code}: {resp.text[:200]}"
        except (requests.RequestException, KeyError, ValueError) as exc:
            problem = f"{type(exc).__name__}: {exc}"
        wait = 20 * attempt
        print(f"    Problem for {start} to {end} ({problem[:80]}); retrying in {wait}s "
              f"(attempt {attempt}/{cfg.WEATHER_MAX_RETRIES})")
        time.sleep(wait)
    raise RuntimeError(f"NASA POWER kept failing for lat={lat}, lon={lon}, {start} to {end}. Last problem: {problem}")


def pull_weather_nasa() -> pd.DataFrame:
    """Download daily weather for every region (primary, core and extra) from NASA POWER (about 10-15 minutes)."""
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Pulling weather (NASA POWER) ...")
    frames = []
    for region, (commodity, lat, lon) in cfg.WEATHER_REGIONS_ALL.items():
        blocks = []
        for start, end in _date_chunks(cfg.WEATHER_START_DATE, cfg.END_DATE, cfg.WEATHER_CHUNK_YEARS):
            blocks.append(_request_nasa_block(lat, lon, start, end))
            time.sleep(cfg.WEATHER_PAUSE_SECONDS)
        df = pd.concat(blocks, ignore_index=True)
        df["temp_mean"] = (df["T2M_MAX"] + df["T2M_MIN"]) / 2
        df = df.rename(columns={"T2M_MAX": "temperature_2m_max", "T2M_MIN": "temperature_2m_min",
                                "PRECTOTCORR": "precip_mm"})
        df["region"], df["commodity"] = region, commodity
        n_missing = int(df[["temp_mean", "precip_mm"]].isna().any(axis=1).sum())
        flag = "OK" if len(df) >= cfg.MIN_EXPECTED_WEATHER_DAYS else "WARNING: fewer days than expected"
        print(f"  {region}: {len(df)} days, {n_missing} with missing values  [{flag}]")
        frames.append(df[["date", "region", "commodity", "temperature_2m_max", "temperature_2m_min",
                          "temp_mean", "precip_mm"]])        # NASA POWER has no et0, so no water balance
    weather = pd.concat(frames, ignore_index=True).sort_values(["date", "region"])
    out_path = cfg.RAW_DIR / "weather_daily_nasa.csv"
    weather.to_csv(out_path, index=False)
    print(f"  Saved {out_path}  ({len(weather)} rows, {weather['region'].nunique()} regions)")
    return weather


# ---------------------------------------------------------------------------
# 4. Currencies of the producing countries (Yahoo Finance)
# ---------------------------------------------------------------------------

def pull_fx() -> pd.DataFrame:
    """Daily closes of the exchange rates in cfg.FX_PAIRS, one column per currency, as quoted by Yahoo."""
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Pulling currencies (Yahoo Finance) ...")
    tickers = {ticker: key for key, (ticker, _) in cfg.FX_PAIRS.items()}
    fx = download_close(tickers)[list(cfg.FX_PAIRS)].dropna(how="all")
    fx.index.name = "date"
    out_path = cfg.RAW_DIR / "fx_daily.csv"
    fx.to_csv(out_path)
    print(f"  Saved {out_path}  ({len(fx)} rows)")
    for key in fx:
        first = fx[key].first_valid_index()
        print(f"    {key} ({cfg.FX_PAIRS[key][0]}): {fx[key].notna().sum()} days, first {first.date() if first is not None else 'none'}")
    return fx


# ---------------------------------------------------------------------------
# 5. El Nino / La Nina (NOAA Climate Prediction Center)
# ---------------------------------------------------------------------------

_SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]


def parse_enso_text(text: str) -> pd.DataFrame:
    """
    Seasonal index file -> one row per three-month season.

    Lines look like "DJF 1950 -1.47" (RONI) or "DJF 1950 24.72 -1.53" (ONI: raw temperature, then anomaly); the
    LAST number of a line is the anomaly. The year is the year of the CENTRE month (DJF 1950 is centred on January 1950).
    Header lines and anything else are ignored.
    """
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] in _SEASONS and parts[1].isdigit():
            try:
                anomaly = float(parts[-1])
            except ValueError:
                continue
            rows.append({"season": parts[0], "year": int(parts[1]),
                         "centre_month": _SEASONS.index(parts[0]) + 1, "anomaly": anomaly})
    return pd.DataFrame(rows)


def pull_enso() -> pd.DataFrame:
    """Download the seasonal ENSO index, trying cfg.ENSO_URLS in order."""
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Pulling El Nino / La Nina index (NOAA CPC) ...")
    problem = "no URL tried"
    for url in cfg.ENSO_URLS:
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            df = parse_enso_text(resp.text)
            if len(df) >= 12 * 60:                               # 1950 to today is about 900 seasons
                df["source"] = url.rsplit("/", 1)[-1]
                out_path = cfg.RAW_DIR / "enso_seasonal.csv"
                df.to_csv(out_path, index=False)
                print(f"  Saved {out_path}  ({len(df)} seasons from {url})")
                return df
            problem = f"{url}: only {len(df)} seasons could be read"
        except requests.RequestException as exc:
            problem = f"{url}: {type(exc).__name__}: {exc}"
        print(f"  Could not use {problem}")
    raise RuntimeError(f"No ENSO file could be read. Last problem: {problem}")


# ---------------------------------------------------------------------------
# What is already on disk, and the command line
# ---------------------------------------------------------------------------

def _columns(name: str) -> list[str] | None:
    path = cfg.RAW_DIR / name
    return list(pd.read_csv(path, nrows=0).columns) if path.exists() else None


def is_complete(source: str) -> bool:
    """True if the raw file of `source` already holds everything the project needs (so it is not downloaded again)."""
    files = {"prices": "commodity_prices.csv", "cot": "cot_legacy.csv", "weather": "weather_daily.csv",
             "nasa": "weather_daily_nasa.csv", "fx": "fx_daily.csv", "enso": "enso_seasonal.csv"}
    cols = _columns(files[source])
    if cols is None:
        return False
    path = cfg.RAW_DIR / files[source]
    if source in ("prices", "fx"):                               # every column must exist AND hold data (not be all empty)
        need = cfg.SOFTS + cfg.EXTENSION_ASSETS if source == "prices" else list(cfg.FX_PAIRS)
        if not set(need) <= set(cols):
            return False
        return bool(pd.read_csv(path, usecols=need).notna().any().all())
    if source == "cot":
        return set(cfg.SOFTS + cfg.EXTENSION_ASSETS) <= set(pd.read_csv(path, usecols=["asset"])["asset"])
    if source in ("weather", "nasa"):
        if source == "weather" and "et0_mm" not in cols:         # an older file without evapotranspiration
            return False
        d = pd.read_csv(path, usecols=["date", "region"], parse_dates=["date"])
        return (set(cfg.WEATHER_REGIONS_ALL) <= set(d["region"])
                and d["date"].min() <= pd.Timestamp(cfg.WEATHER_START_DATE) + pd.Timedelta(days=31))
    return True


SOURCES = {"prices": pull_prices, "cot": pull_cot, "weather": pull_weather, "nasa": pull_weather_nasa,
           "fx": pull_fx, "enso": pull_enso}


def summarise_raw_data() -> None:
    """Print date range and size of each raw file that exists."""
    print("\nRaw data summary\n----------------")
    for name in ["commodity_prices.csv", "cot_legacy.csv", "weather_daily.csv", "weather_daily_nasa.csv", "fx_daily.csv"]:
        path = cfg.RAW_DIR / name
        if not path.exists():
            print(f"  {name}: not found")
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        print(f"  {name}: {len(df):>6} rows, {df['date'].min().date()} to {df['date'].max().date()}")
    path = cfg.RAW_DIR / "enso_seasonal.csv"
    print(f"  enso_seasonal.csv: {len(pd.read_csv(path)) if path.exists() else 'not found'} seasons")


def pull(only=None, force: bool = False) -> None:
    """Download the sources in `only` (all by default); a file that is already complete is kept unless `force`."""
    for name in only or SOURCES:
        if not force and is_complete(name):
            print(f"{name}: already complete, not downloaded again (use --force to refresh)")
        else:
            SOURCES[name]()
    summarise_raw_data()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull all raw data for the project.")
    parser.add_argument("--only", nargs="+", choices=list(SOURCES), help="pull only these sources")
    parser.add_argument("--force", action="store_true", help="download again even if the file is complete")
    args = parser.parse_args()
    pull(args.only, args.force)


if __name__ == "__main__":
    main()
