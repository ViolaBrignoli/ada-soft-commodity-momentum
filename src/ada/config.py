"""
config.py
=========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Every setting that more than one module needs lives here, so nothing is
copied between files (course requirement 4.9) and every choice that affects
the results can be found, and changed, in one place.

The settings are grouped as: paths, universe and dates, raw-data sources,
feature definitions, validation design, portfolio construction, statistics.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# ROOT is the repository folder, found from this file's own location, so the
# code works from the terminal, from VS Code and from the notebooks alike.
# ADA_WORKDIR is only a hook for the automated tests, which point it at a
# temporary folder so they never touch the real data.
ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("ADA_WORKDIR", ROOT))

# UNIVERSE and WEATHER_SOURCE select the variant of the analysis. The defaults are the main analysis; the other
# values exist for the pre-specified robustness runs. Each variant has its own prepared data and writes its tables
# and figures under results/robustness/<variant>/, so the main results are never overwritten.
#   UNIVERSE        ag7 (default)   seven agricultural futures: the softs of the proposal (cocoa, coffee, sugar) plus
#                                   orange juice, corn, wheat and soybeans. Cotton, the fourth soft of the proposal,
#                                   was dropped on 10 December 2026, before any result of this design existed, because
#                                   Yahoo Finance no longer serves its price history (docs/PRESPEC.md, section 2).
#                   softs3          the three softs of the proposal alone (the comparison with the first analysis)
#   WEATHER_SOURCE  era5 (default)  Open-Meteo / ERA5 reanalysis
#                   nasa            NASA POWER (MERRA-2) reanalysis: the robustness check on the weather source
#   HORIZON         4 (default)     the label asks whether the trade profits over the next 4 weeks
#                   13              the same question over 13 weeks: weather that acts slowly on prices has a quarter
#                                   to work in (the horizon check of the weather-in-time design, docs/PRESPEC.md, section 10)
# Choose them from the terminal:  ADA_WEATHER_SOURCE=nasa python -m ada.prep.features
UNIVERSE = os.environ.get("ADA_UNIVERSE", "ag7")
WEATHER_SOURCE = os.environ.get("ADA_WEATHER_SOURCE", "era5")
HORIZON = os.environ.get("ADA_HORIZON", "4")
if UNIVERSE not in ("ag7", "softs3"):
    raise ValueError("ADA_UNIVERSE must be 'ag7' or 'softs3'")
if WEATHER_SOURCE not in ("era5", "nasa"):
    raise ValueError("ADA_WEATHER_SOURCE must be 'era5' or 'nasa'")
if HORIZON not in ("4", "13"):
    raise ValueError("ADA_HORIZON must be '4' or '13'")
VARIANT = "_".join(v for v, default in ((UNIVERSE, "ag7"), (WEATHER_SOURCE, "era5"), ("h" + HORIZON, "h4"))
                   if v != default) or "main"


def results_dir(variant: str = "main") -> Path:
    """The ONE results folder: the main analysis in results/, a robustness run in results/robustness/<variant>/."""
    return WORK / "results" if variant == "main" else WORK / "results" / "robustness" / variant


RAW_DIR = WORK / "data" / "raw"
PROCESSED_DIR = WORK / "data" / "processed" / VARIANT      # prepared tables and the forecasts (intermediate, rebuilt by code)
RESULTS_DIR = results_dir(VARIANT)                          # what the paper uses: tables/ and figures/
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# ---------------------------------------------------------------------------
# Universe and dates
# ---------------------------------------------------------------------------
SOFTS = ["cocoa", "coffee", "sugar"]                              # the softs of the approved proposal (cotton: see above)
EXTENSION_ASSETS = ["orange_juice", "corn", "wheat", "soybeans"]   # added to widen the sample (docs/PRESPEC.md)
ASSETS = SOFTS if UNIVERSE == "softs3" else SOFTS + EXTENSION_ASSETS
GROUP_OF = {a: ("original softs" if a in SOFTS else "added assets") for a in SOFTS + EXTENSION_ASSETS}

# Both ends are fixed on purpose: prices, positioning and weather then cover
# exactly the same window, and re-running the pull later cannot silently add
# newer data and change the results.
START_DATE = "2000-01-01"
END_DATE = "2026-09-01"

# ---------------------------------------------------------------------------
# Raw data sources (used by data_pull.py)
# ---------------------------------------------------------------------------
# Yahoo Finance continuous front-month futures tickers.
TICKERS = {"CC=F": "cocoa", "KC=F": "coffee", "SB=F": "sugar"}

# Fragment used to find each commodity in the CFTC `commodity_name` field.
# An exact-match filter silently lost most of the commodities in an
# early version, because the CFTC naming is not consistent over 26 years.
COT_NAME_FRAGMENTS = {"cocoa": "COCOA", "coffee": "COFFEE", "sugar": "SUGAR"}
COT_URL = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"  # Legacy, Futures-Only

# Added assets (data_pull.py pulls them into the same raw files as the softs).
# Selection rule, fixed before any result was looked at (docs/PRESPEC.md): US-listed futures on an
# agricultural commodity whose price is driven by weather in identifiable growing regions, with a continuous
# Yahoo series from 2000 and a CFTC Legacy Futures-Only report. The CFTC contract-market code is used instead
# of a name fragment: "WHEAT" alone matches Chicago, Kansas City and Minneapolis wheat, and the Chicago name
# changed in 2017, so a name filter would silently splice different markets.
TICKERS_EXT = {"OJ=F": "orange_juice", "ZC=F": "corn", "ZW=F": "wheat", "ZS=F": "soybeans"}
COT_CONTRACT_CODES = {"orange_juice": "040701",   # FRZN CONCENTRATED ORANGE JUICE, ICE Futures U.S.
                      "corn": "002602",           # CORN, Chicago Board of Trade
                      "wheat": "001602",          # WHEAT (soft red winter), Chicago Board of Trade
                      "soybeans": "005602"}       # SOYBEANS, Chicago Board of Trade
MIN_EXPECTED_COT_ROWS = 1200  # ~1,395 weekly reports per commodity over the window

# Weather: region -> (commodity, latitude, longitude). Each region is ONE
# ERA5 grid point (~25 km), a deliberately simple stand-in for a growing
# area. Coordinates are approximate points inside the main growing areas.
WEATHER_REGIONS = {
    "ivory_coast_cocoa": ("cocoa", 6.88, -6.45),            # Daloa area, Ivory Coast
    "ghana_cocoa": ("cocoa", 6.69, -1.62),                  # Kumasi area, Ghana
    "minas_gerais_coffee": ("coffee", -21.55, -45.43),      # Varginha area, Brazil
    "central_highlands_coffee": ("coffee", 12.67, 108.04),  # Buon Ma Thuot area, Vietnam
    "centre_south_sugar": ("sugar", -21.18, -47.81),        # Ribeirao Preto area, Brazil
    "maharashtra_sugar": ("sugar", 16.70, 74.24),           # Kolhapur area, India
}
# Regions added for the extension. "core" regions feed the weather features of the ag7 universe (like the
# six above feed the three softs); "extra" regions only enter the regional attribution analysis (regions.py),
# which asks which growing region's weather matters for which commodity. Same rule as above: one ERA5 grid
# point inside the main growing area, chosen by production share and fixed before any result was looked at.
WEATHER_REGIONS_EXT_CORE = {
    "sao_paulo_orange_juice": ("orange_juice", -20.95, -48.48),   # Bebedouro, citrus belt of Sao Paulo state
    "florida_orange_juice": ("orange_juice", 27.90, -81.60),      # Polk County, Florida
    "iowa_corn": ("corn", 42.03, -93.62),                         # Ames, Iowa
    "illinois_soybeans": ("soybeans", 40.48, -88.99),             # Bloomington, Illinois
    "mato_grosso_soybeans": ("soybeans", -12.55, -55.72),         # Sorriso, Mato Grosso, Brazil
    "kansas_wheat": ("wheat", 38.40, -98.20),                     # central Kansas
    "krasnodar_wheat": ("wheat", 45.04, 39.00),                   # Krasnodar, Russia
}
WEATHER_REGIONS_EXTRA = {
    "colombia_coffee": ("coffee", 5.07, -75.52),                  # Manizales, Colombia (arabica)
    "ecuador_cocoa": ("cocoa", -2.00, -79.90),                    # Guayas, Ecuador
    "indonesia_cocoa": ("cocoa", -2.90, 119.90),                  # Sulawesi, Indonesia
    "thailand_sugar": ("sugar", 15.70, 100.10),                   # Nakhon Sawan, Thailand
    "nebraska_corn": ("corn", 41.20, -98.00),                     # Nebraska
    "argentina_soybeans": ("soybeans", -32.90, -60.70),           # Rosario area, Argentina
    "france_wheat": ("wheat", 48.60, 2.50),                       # Paris basin, France
}
WEATHER_REGIONS_ALL = {**WEATHER_REGIONS, **WEATHER_REGIONS_EXT_CORE, **WEATHER_REGIONS_EXTRA}
# The regions whose weather feeds the features of the chosen universe (the same rule for every asset).
FEATURE_REGIONS = [r for r, v in {**WEATHER_REGIONS, **WEATHER_REGIONS_EXT_CORE}.items() if v[0] in ASSETS]
NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_PARAMETERS = "T2M_MAX,T2M_MIN,PRECTOTCORR"
NASA_FILL_VALUE = -999.0

# Weather is pulled from earlier than prices and positioning because an anomaly needs WEATHER_MIN_YEARS
# of history for the same calendar week: pulling from 1995 lets the first usable weeks fall in 2001
# (the first year with a 52-week momentum and a year of positioning) instead of 2005.
WEATHER_START_DATE = "1995-01-01"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
# et0 = FAO reference evapotranspiration: how much water the air could take from a well-watered crop that day.
# Rain minus et0 is a simple "water balance", a standard way to measure drought that rain alone misses.
WEATHER_DAILY_VARS = "temperature_2m_max,temperature_2m_min,precipitation_sum,et0_fao_evapotranspiration"
WEATHER_CHUNK_YEARS = 5
WEATHER_PAUSE_SECONDS = 1.5
WEATHER_MAX_RETRIES = 5
MIN_EXPECTED_WEATHER_DAYS = 11000   # WEATHER_START_DATE to END_DATE is about 11,570 days

# Currencies of the producing countries (Yahoo Finance). The idea (Chen, Rogoff and Rossi, 2010, QJE): the currency
# of a commodity exporter reflects expectations about the commodity's price, and a weak producer currency makes
# farmers sell more of their crop. Each pair is (Yahoo ticker, orientation): +1 if the quote is dollars per unit of
# the currency (the currency gets stronger when the number rises), -1 if it is units of the currency per dollar.
# "Strength" below is always the value of the producer currency in dollars. Fixed before any result was seen,
# by production share (docs/PRESPEC.md); each commodity averages the currencies listed for it.
FX_PAIRS = {"brl": ("BRL=X", -1), "cop": ("COP=X", -1), "inr": ("INR=X", -1), "thb": ("THB=X", -1),
            "eur": ("EURUSD=X", +1), "aud": ("AUDUSD=X", +1), "cad": ("CAD=X", -1), "rub": ("RUB=X", -1)}
FX_BY_ASSET = {"cocoa": ["eur"],                     # Ivory Coast: CFA franc, pegged to the euro
               "coffee": ["brl", "cop"],             # Brazil, Colombia
               "sugar": ["brl", "inr", "thb"],       # Brazil, India, Thailand
               "orange_juice": ["brl"],              # Brazil
               "corn": ["brl"],                      # Brazil
               "wheat": ["aud", "cad", "rub"],       # Australia, Canada, Russia
               "soybeans": ["brl"]}                  # Brazil
FX_WINDOWS = (4, 13)               # weeks over which the currency move is measured
FX_START_NOTE = "Yahoo Finance history of most currency pairs starts in December 2003"
MIN_EXPECTED_FX_DAYS = 5000

# El Nino / La Nina: the ocean-temperature cycle in the tropical Pacific that shifts rainfall in many growing regions
# at once (published by NOAA's Climate Prediction Center). Several files are tried in this order.
ENSO_URLS = ("https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt",
             "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt")
ENSO_LAG_MONTHS = 3     # a 3-month season centred on month m (ends m+1) is used from the first day of month m+3

# Weather extremes counted in the daily temperatures (agronomic thresholds, fixed in advance):
FROST_C = 2.0           # a day with a minimum air temperature at or below this is a frost day (coffee is damaged at about 2 C)
HEAT_C = 35.0           # a day with a maximum air temperature at or above this is a heat-stress day (crops, corn)

# ---------------------------------------------------------------------------
# Information timing
# ---------------------------------------------------------------------------
# A COT report describes positions as of a TUESDAY and is published the
# following FRIDAY at 15:30 US Eastern, after these futures have settled.
# Decisions are taken at the Friday close, so a report can first be used at
# the Friday close one week after its publication: Tuesday + 10 days.
COT_LAG_DAYS = 10
# The merge tolerates a missing report, but not a stale one.
COT_MAX_STALENESS_DAYS = 14

# ---------------------------------------------------------------------------
# Feature definitions (features.py)
# ---------------------------------------------------------------------------
WEEKS_PER_YEAR = 52
MOM_HORIZONS = (4, 13, 26, 52)   # weeks
VOL_WINDOW = 26                  # weeks, for trailing volatility
VOL_FLOOR = 0.05                 # annualised; avoids dividing by ~0
CROWD_WINDOW = 156               # weeks (~3 years) for the positioning z-score
CROWD_MIN_PERIODS = 52
CROWD_CHANGE_WEEKS = 4
OI_GROWTH_WEEKS = 13
WEATHER_MIN_YEARS = 5            # years of history before an anomaly is defined
# Anomalies are always measured against the SAME calendar window of EARLIER years only (never the future).
# Rain: square root of the window total. Water balance: rain minus et0, window total (it can be negative: a deficit).
# Frost and heat: the number of such days in the window. Standard deviations are floored (in the units of each
# variable) so that a region with no variation in earlier years does not produce infinite anomalies.
PRECIP_STD_FLOOR = 1.0           # square-root-mm units: ignores differences of about a millimetre
WATER_STD_FLOOR = 10.0           # mm
EXTREME_STD_FLOOR = 1.0          # days
ANOMALY_CLIP = 5.0               # weather z-scores are clipped to +-5
WEATHER_WINDOWS = (4, 13)        # weeks over which rain, temperature and water-balance anomalies are built
EXTREME_WINDOW = 13              # weeks over which frost and heat days are counted

# Weather in time (docs/PRESPEC.md, section 10). Two things the plain 4- and 13-week anomalies cannot see:
#   WHEN   a frost or a drought damages a crop only in its critical months, so an anomaly that is averaged over a window
#          of any 13 weeks of the year is diluted by the weeks in which it does not matter. Each anomaly is therefore
#          also given weighted by the share of its window that falls inside the critical season of the region.
#   HOW LONG  a dry spell works on a crop (and on the price of its harvest) over months, while the label looks only
#          4 weeks ahead. The rain and water-balance anomalies are therefore also measured over 26 and 52 weeks.
# The critical months below were taken from public crop calendars and agronomic sources (the "basis" of each region)
# and are part of the specification: they are not tuned on prices, and no month is changed after a run.
#   growth  the months in which rain, temperature and heat decide the crop (flowering, pod set, grain filling, the
#           rainy season of the cane, the dry-season dormancy of robusta) - used for rain, temperature, water balance, heat
#   frost   the months in which a frost can destroy the crop - used for frost days; () where frost is no documented risk
CROP_CALENDAR = {
    "ivory_coast_cocoa": {"growth": (1, 2, 6, 7, 8), "frost": (),
                          "basis": "rain at flowering of the Oct-Mar main crop (Jun-Aug) and in the Jan-Feb dry season that sets the Apr-Sep mid-crop "
                                   "(Reuters/farmer reports; Albright et al. 2026, Harvard Salata Institute)"},
    "ghana_cocoa": {"growth": (1, 2, 6, 7, 8), "frost": (),
                    "basis": "as Ivory Coast: heavy rain at flowering and dry-season drought explain about two thirds of the variation "
                             "of Ghana's output (Albright et al. 2026)"},
    "minas_gerais_coffee": {"growth": (9, 10), "frost": (6, 7, 8),
                            "basis": "main flowering in September and October (USDA FAS, Brazil Coffee Annual 2026); core frost season "
                                     "early June to mid-August (AccuWeather; Cepea)"},
    "central_highlands_coffee": {"growth": (1, 2, 3, 4), "frost": (),
                                 "basis": "robusta: dry season January-April, irrigation and the blossom showers of February-March "
                                          "(Frontiers in Environmental Science 2022; Agricultural Water Management 2018)"},
    "centre_south_sugar": {"growth": (12, 1, 2, 3), "frost": (6, 7, 8),
                           "basis": "cane grows in the rainy season, rain strengthening from December to March; January-March "
                                    "dryness cuts the yield (Safras & Mercado; G1/Tridge); winter cold and frost damage buds"},
    "maharashtra_sugar": {"growth": (6, 7, 8, 9), "frost": (),
                          "basis": "the June-September monsoon feeds the cane (Safras & Mercado; MSF Sugar)"},
    "sao_paulo_orange_juice": {"growth": (8, 9, 10), "frost": (),
                               "basis": "flowering after the first rains of August to October and the fruit set that follows "
                                        "(Fundecitrus crop forecasts 2023, 2026)"},
    "florida_orange_juice": {"growth": (2, 3, 4), "frost": (12, 1, 2),
                             "basis": "bloom from mid-February to early April (UF/IFAS CREC); freezes, mainly December-February, "
                                      "shaped the whole Florida citrus belt (UF/IFAS Citrus Production Guide)"},
    "iowa_corn": {"growth": (7, 8), "frost": (),
                  "basis": "silking and pollination in July, grain filling in August (USDA NASS Iowa Crop Progress; Iowa State Extension)"},
    "illinois_soybeans": {"growth": (7, 8), "frost": (),
                          "basis": "bloom in July, pod setting from mid-July to mid-August (USDA NASS Illinois Crop Progress)"},
    "mato_grosso_soybeans": {"growth": (12, 1, 2), "frost": (),
                             "basis": "planting September-December, flowering, pod setting and pod filling December-February "
                                      "(Brazilian planting calendar, MAPA; DTN South America)"},
    "kansas_wheat": {"growth": (4, 5, 6), "frost": (),
                     "basis": "jointing in April, heading in May, colouring and harvest in June (USDA NASS Kansas Crop Progress)"},
    "krasnodar_wheat": {"growth": (4, 5, 6), "frost": (12, 1, 2),
                        "basis": "heat and dryness in April-June decide the southern Russian crop (USDA FAS 2012, 2025; JRC 2024); "
                                 "winter frost on uncovered fields (Moscow Times 2012; USDA FAS 2025)"},
}
SEASON_WINDOW = 13               # weeks over which the in-season share of an anomaly is measured (the long anomaly window)
MEMORY_WINDOWS = (26, 52)        # weeks over which rain and the water balance are also accumulated

PRICE_LEVEL = ["mom_4", "mom_13", "mom_26", "mom_52", "vol_26"]
PRICE_FEATURES = PRICE_LEVEL + ["dir_mom_4", "dir_mom_13", "dir_mom_26"]
CROWD_LEVEL = ["crowd_z", "crowd_chg_4", "oi_growth_13"]
CROWD_FEATURES = CROWD_LEVEL + ["dir_crowd_z", "dir_crowd_chg_4"]
# Weather and climate. The water balance needs et0, which ERA5 provides and the NASA source does not.
WEATHER_LEVEL = (["precip_z_4", "precip_z_13", "temp_z_4", "temp_z_13"]
                 + (["water_z_4", "water_z_13"] if WEATHER_SOURCE == "era5" else [])
                 + ["frost_z_13", "heat_z_13", "enso"])
WEATHER_FEATURES = WEATHER_LEVEL + ["dir_" + x for x in WEATHER_LEVEL]
# T, "weather in time": the 13-week anomalies weighted by the share of the window inside the critical season (s), and the
# rain and water-balance anomalies over 26 and 52 weeks. W is left exactly as it was; T is added next to it.
TIMING_LEVEL = (["precip_s_13", "temp_s_13"] + (["water_s_13"] if WEATHER_SOURCE == "era5" else []) + ["frost_s_13", "heat_s_13"])
MEMORY_LEVEL = ([f"precip_z_{w}" for w in MEMORY_WINDOWS]
                + ([f"water_z_{w}" for w in MEMORY_WINDOWS] if WEATHER_SOURCE == "era5" else []))
TIME_LEVEL = TIMING_LEVEL + MEMORY_LEVEL
TIME_FEATURES = TIME_LEVEL + ["dir_" + x for x in TIME_LEVEL]
FX_LEVEL = [f"fx_ret_{w}" for w in FX_WINDOWS]
CURRENCY_FEATURES = FX_LEVEL + ["dir_" + x for x in FX_LEVEL]
# Features that also appear multiplied by the side of the trade ("in the direction of the trend").
DIRECTION_BASES = ["mom_4", "mom_13", "mom_26", "crowd_z", "crowd_chg_4"] + WEATHER_LEVEL + TIME_LEVEL + FX_LEVEL

# The feature sets of the ablation: what does each information source add to prices alone?
# PCWF is the full set of the pre-specified question (H1, H2). PWT and PCWFT add the weather-in-time group T to the weather
# block: the question there is whether WHEN and HOW LONG weather acted adds anything to the weather anomalies alone.
FEATURE_SETS = {
    "P": PRICE_FEATURES,
    "PC": PRICE_FEATURES + CROWD_FEATURES,
    "PW": PRICE_FEATURES + WEATHER_FEATURES,
    "PF": PRICE_FEATURES + CURRENCY_FEATURES,
    "PCWF": PRICE_FEATURES + CROWD_FEATURES + WEATHER_FEATURES + CURRENCY_FEATURES,
    "PWT": PRICE_FEATURES + WEATHER_FEATURES + TIME_FEATURES,
    "PCWFT": PRICE_FEATURES + CROWD_FEATURES + WEATHER_FEATURES + TIME_FEATURES + CURRENCY_FEATURES,
}
FEATURE_SET_LABELS = {
    "P": "Prices only",
    "PC": "Prices + positioning",
    "PW": "Prices + weather and climate",
    "PF": "Prices + currencies",
    "PCWF": "Prices + positioning + weather + currencies",
    "PWT": "Prices + weather and climate + weather in time",
    "PCWFT": "All sources + weather in time",
}
CORE_SETS = ["P", "PC", "PW", "PF", "PCWF"]     # the sources of the pre-specified question (H1, H2)
TIME_SETS = ["PWT", "PCWFT"]                    # the same with the weather-in-time group T (H3)
BASE_SET, FULL_SET = "P", "PCWF"     # the headline contrast is FULL_SET minus BASE_SET
TIME_BASE_SET, TIME_SET = "PW", "PWT"   # the weather-in-time contrast (H3) is TIME_SET minus TIME_BASE_SET
SAMPLE_SET = "PCWFT"                 # a row is kept only if every feature of this set (all of them) exists: one sample for all sets

# ---------------------------------------------------------------------------
# Labels and validation design (features.py, validation.py, walkforward.py)
# ---------------------------------------------------------------------------
LABEL_HORIZON = int(HORIZON)      # weeks: "does the momentum trade profit over the next 4 weeks?" (13 in the horizon check)
TARGET_CLIP = 3.0                 # clip of the volatility-adjusted payoff used as regression target
# Stacked signals (stacking.py): the same trade judged under several momentum lookbacks.
PRIMARY_LOOKBACK = 52             # weeks: the pre-registered trade (sign of the 12-month return)
STACK_LOOKBACKS = (13, 26, 52)    # weeks: trades used for TRAINING in the stacked regime
STACK_EXTRA_FEATURES = ["lookback_yrs"]   # tells the model which lookback a training row belongs to
DEV_YEARS = list(range(2012, 2019))    # walk-forward used to choose among models
TEST_YEARS = list(range(2019, 2027))   # final test: looked at once, never tuned on
TEST_START = "2019-01-01"
SEED = 42

# ---------------------------------------------------------------------------
# Daily analysis with a one-week label (studies/daily.py, prep/daily.py)
# ---------------------------------------------------------------------------
# The same trade and the same feature sets, judged every trading day over the NEXT 5 TRADING DAYS. Consecutive daily
# rows then share 4 of 5 outcome days (instead of 19 of 20 with a 4-week label), so the extra rows carry real information
# and not just overlap. Features keep their weekly names: mom_4 is the 20-day momentum, mom_13 the 65-day one, and so on.
TRADING_DAYS = 252
DAILY_LABEL_DAYS = 5
DAILY_MOM_DAYS = {4: 20, 13: 65, 26: 130, 52: 260}   # weeks -> trading days
DAILY_VOL_DAYS = 130
DAILY_FX_DAYS = {4: 20, 13: 65}
DAILY_COT_LAG_DAYS = 7           # a report (Tuesday) is published Friday after the close; it is used from the next Tuesday
DAILY_MODELS = ("ridge", "lasso", "logit", "hgb")   # the Gaussian process (cubic cost) and the LSTM (slow) are weekly only
DAILY_BOOTSTRAP_BLOCK = 65       # trading days (13 weeks), as in the weekly analysis
DAILY_TRANCHES = 5               # a 5-day trade is run as 5 overlapping daily tranches

# ---------------------------------------------------------------------------
# Portfolio construction and costs (strategies.py)
# ---------------------------------------------------------------------------
TARGET_VOL = 0.10                 # annualised volatility target of each asset's position
TRANCHES = LABEL_HORIZON          # a 4-week trade is run as 4 overlapping weekly tranches (13 for the 13-week trade)
MAX_ASSET_WEIGHT = 0.5
COST_BPS = 5.0                    # one-way transaction cost, basis points of traded notional
COST_SENSITIVITY_BPS = (0.0, 5.0, 10.0, 20.0)
RULE_CROWD_THRESHOLD = 2.0        # rule-based overlay: position reaches zero at this crowding z-score

# ---------------------------------------------------------------------------
# Statistics (evaluation.py)
# ---------------------------------------------------------------------------
BOOTSTRAP_BLOCK = 13 if LABEL_HORIZON == 4 else 2 * LABEL_HORIZON   # weeks; covers the overlap of the labels and tranches
# ADA_FAST=1 (set by `python run.py --fast`) uses fewer bootstrap draws: a quick first look, not the final numbers.
FAST = os.environ.get("ADA_FAST", "0") == "1"
BOOTSTRAP_DRAWS = 1000 if FAST else 5000
AUC_BOOTSTRAP_DRAWS = 300 if FAST else 2000
