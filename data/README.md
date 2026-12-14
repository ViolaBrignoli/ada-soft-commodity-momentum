# Data

Where the data come from, what each file holds, and under which licence (course requirement 4.15).

```bash
python run.py --stage data          # or: PYTHONPATH=src python -m ada.data.data_pull
```

A file that is already complete is not downloaded again; to replace one, delete it or use `--force`. The end date of every series is fixed in `src/ada/config.py` (1 September 2026), so downloading again later cannot silently add newer data.

| File in `data/raw/` | Source | Content | Licence | In the repository |
|---|---|---|---|---|
| `commodity_prices.csv` | Yahoo Finance (`yfinance`) | daily continuous front-month futures prices, 7 commodities, from 2000 | personal and research use, not redistributable | no, downloaded by the code |
| `fx_daily.csv` | Yahoo Finance | daily exchange rates of the producer countries, from 2003 | as above | no, downloaded by the code |
| `cot_legacy.csv` | CFTC Commitments of Traders, legacy futures-only | weekly positions of non-commercial traders, 7 commodities | public | yes (snapshot) |
| `weather_daily.csv` | Open-Meteo, ERA5 reanalysis (Copernicus) | daily rain, temperature and evapotranspiration, 20 growing regions (13 used as features), from 1995 | CC BY 4.0 | yes (snapshot) |
| `weather_daily_nasa.csv` | NASA POWER (MERRA-2) | the same without evapotranspiration, for the robustness check | open | yes (snapshot) |
| `enso_seasonal.csv` | NOAA Climate Prediction Center | El Niño / La Niña index (relative ONI) | public | yes (snapshot) |

**Why a snapshot of the open-licence files.** The weather download takes about two hours because the free service limits requests; the snapshot is the exact data behind the results, so a reader can reproduce them in about half an hour. The Yahoo Finance files are not redistributed because of their terms of use; they are a minute's download, and the results of the final run are saved in `results/` as the record (requirement 4.25).

**The crop calendar is not a download.** The critical months of each growing region (growth and frost months, used by the weather-in-time features) are written in `src/ada/config.py` (`CROP_CALENDAR`), each with the public sources they come from (USDA NASS and FAS, UF/IFAS, Fundecitrus, Safras & Mercado and others); `results/tables/crop_calendar.csv` lists them and the paper shows them in a table. They are taken from the sources and are not fitted to the data.

Attribution: weather data from Open-Meteo.com (ERA5, Copernicus Climate Change Service, CC BY 4.0); NASA POWER; CFTC; NOAA CPC.

`data/processed/<variant>/` is written by the preparation and forecast stages and is rebuilt by code (`main`, or `softs3`, `nasa`, `h13` for the robustness runs); it is not committed.
