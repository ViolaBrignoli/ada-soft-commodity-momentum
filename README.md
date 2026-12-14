# Can weather, crowding and currencies tell us when a commodity trend will continue?

Individual project for *Advanced Data Analytics* (HEC Lausanne, autumn 2026) by **Viola Brignoli**.

> **Research question.** Can weather, speculator crowding and producer-country currencies tell us when a commodity price trend will continue, and can machine learning profit from it?

## The story in one minute

Commodity prices that have risen for a year often keep rising for a while. This is *momentum*, or trend following, and it is one of the oldest trading ideas. But sometimes the trend breaks, and a trend follower cannot tell in advance which time that will be.

This project takes the simple bet "the trend continues" on **seven agricultural futures** (cocoa, coffee, sugar, orange juice, corn, wheat, soybeans) every week for 22 years. It then asks whether three kinds of free, public information can tell us **before** the bet which ones will pay:

| Signal | What it is | Why it could matter |
|---|---|---|
| **Weather and climate** | rain, temperature, water balance, frost days and heat days in growing regions, plus the El Niño index; read **with the crop calendar** (a frost counts in the frost season, a drought in the growing season) **and with memory** (rain and water balance over 4, 13, 26 and 52 weeks) | a drought or a frost destroys supply and moves prices, but only at certain times of the crop's year, and a dry spell works over months |
| **Crowding** | how many speculators already hold the bet (CFTC reports) | a crowded trend can reverse when they leave |
| **Currencies** | exchange rates of the producing countries (Brazil, India, Colombia, ...) | a weak producer currency makes exporters sell more, which pushes prices down |

Six machine-learning models, from ridge regression to a neural network, are trained on the past only (*purged walk-forward validation*), judged on 2019-2026 data they never saw, and turned into a portfolio that pays trading costs.  **A negative result is a valid outcome and is reported as such.**

## What was found

The tests, all on the 2019-2026 test years (`results/tables/`). H1, H2, D1 and D2 are the original design; H3 asks the same question of a weather block that knows the calendar and has a memory:

| | Question | Result | Verdict |
|---|---|---|---|
| **H1** | Do weather, crowding and currencies raise the forecast quality (AUC) over prices alone? | logit +0.005 [-0.026, 0.033]; the six models range from -0.011 to +0.013; Holm p = 1.0 | not supported |
| **H2** | Does the machine-learning strategy beat plain trend following after costs? | net Sharpe 0.13 against 0.22; difference -0.09 [-0.74, 0.58] | not supported |
| **D1** | The same as H1 with one row per trading day and a one-week label | logit -0.005 [-0.022, 0.011]; the four models range from -0.009 to -0.005 | not supported |
| **D2** | The same as H2 with the daily strategy | net Sharpe difference +0.30 [-0.28, 0.84] | not supported |
| **H3** | Does weather add skill once it knows the crop calendar and is remembered for 26 and 52 weeks (PWT against PW)? | `results/tables/auc_difference_tests_test.csv`, row "PWT minus PW" | decided by the run |

Exploratory analyses point the same way: none of 54 region-by-variable weather tests survives the Holm correction (3 are significant before it, 2.7 expected by chance); the crowding-by-weather pattern found in 2012-2018 does not appear in 2019-2026; and the result holds with a second weather source (NASA POWER) and on the three softs of the original proposal alone (where the extra signals, if anything, lowered the AUC).

**How much can a null be trusted?** The 7,887 labelled weekly rows overlap and are worth about 2,000 independent observations. A planted-effect simulation on fake data shows that a test of this size finds a planted effect in only 12 to 32% of fake worlds, depending on the effect's size. The honest conclusion is therefore "no evidence that these signals help", **not** "they cannot help". The paper builds on this distinction.

## What is original here

* **Weather matched to where each crop grows.** Cocoa is tied to Ghana and the Ivory Coast, coffee to Brazil, Vietnam and Colombia, corn to Iowa, and so on: growing regions (13 as features, 7 more in the regional attribution), each with rain, temperature, water balance, frost days and heat days measured against the same weeks of *earlier* years only, plus the El Niño index. A regional attribution then asks which region matters for which commodity, with a Holm correction for the 54 tests.
* **Weather in time.** A frost or a drought damages a crop only in its critical months, and a dry spell works on the crop and its price over many months. The weather features therefore carry the **crop calendar** of every growing region (13 regions, from public sources: USDA, FAS, UF/IFAS, Fundecitrus, Safras and others) and a **memory** of 26 and 52 weeks, and a 13-week label checks whether slow effects need more than the 4-week horizon (`config.CROP_CALENDAR`, group T, hypothesis H3).
* **Forecasting the trade, not the price.** The models do not predict where a price goes; they judge whether the trend bet will work this time (*meta-labelling*), which is the question a trend follower actually faces.
* **Honest statistics for overlapping data.** Labels that overlap are counted as fewer independent observations, intervals come from a block bootstrap, and a **planted-effect simulation** measures how large an effect this design could detect. A null result is then a measured statement, not a shrug.
* **Fully reported.** Hypotheses and decision rules were written down before the results, and every analysis that was run is reported, nulls included.

## The six chapters

The repository follows the order of the paper. Each stage can be run alone, and each chapter has a notebook that runs top to bottom in a fresh kernel.

| # | Chapter | Question | Notebook | Code in `src/ada/` | Writes |
|---|---|---|---|---|---|
| 1 | Data | What can we observe? | `01_data` | `data/data_pull` | `data/raw/` |
| 2 | Prepare | What did we know at the time of each trade? | `02_prepare` | `data/cleaning`, `prep/features`, `prep/daily` | `data/processed/` |
| 3 | Forecast | What would a model have said, using only the past? | `03_forecast` | `forecast/` | `data/processed/` (forecasts) |
| 4 | Evaluate | Did the extra information help? (H1, H2) | `04_evaluate` | `evaluate/`, `report/report` | `results/` |
| 5 | Studies | Is the answer robust, and where could an effect hide? (D1, D2, regions, interaction, power) | `05_studies` | `studies/` | `results/` |
| 6 | Report | How do results become the paper's tables? | `06_report` | `report/paper_tables` | `paper/tables/` |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                    # everything: download what is missing, then all six chapters (about 45 minutes)
```

`python run.py --fast` is a shorter check that everything works (no Gaussian process, no LSTM, fewer bootstrap draws); its numbers are **not** the final ones.

| Command | What it does |
|---|---|
| `python run.py --list` | show the steps without running them |
| `python run.py --skip-download` | never download; use the files in `data/raw/` |
| `python run.py --stage prepare forecast` | only some stages: `data prepare forecast evaluate studies simulations robustness tables` |
| `python run.py --skip-robustness --skip-simulations` | leave out the NASA, three-soft, 13-week-label and fake-data checks |
| `python -m pytest tests` | the automatic tests (fake data only, no internet needed) |
| `PYTHONPATH=src python -m ada.forecast.walkforward` | any single module can be run alone |

Every step is safe to repeat; a failing step stops the run and says which stage to repeat. All tables and figures end up in **`results/`** and the time of every step in `results/run_time.csv`.

### Running time and resources (requirement 4.24)

* **Hardware:** a normal CPU is enough, no GPU. The raw data are about 35 MB.
* **Internet:** needed to download prices, positioning, currencies, weather and the El Niño index. The open-licence files (weather, positioning, El Niño) are already in `data/raw/` as a frozen snapshot, so a fresh clone only downloads the Yahoo Finance series, which takes about a minute.
* **Measured on a MacBook Air (8 cores, 9 GB memory):** a first full run of the analysis without the weather-in-time sets and the 13-week check (26 steps) took **31.8 minutes**, including the Gaussian process, the LSTM, the simulations and the robustness runs; the seven feature sets and four more robustness steps add about a third. Every run rewrites `results/run_time.csv` with the time of each step. The first download of all raw data took 2 h 13 min, almost all of it the weather (below); it is needed once only.
* **Beyond the provided workspace:** nothing. PyTorch is optional (without it the LSTM is left out and the report says so).
* **Nuvolos:** `git clone` into the workspace, `pip install -r requirements.txt`, `python run.py --fast` as a check, then `python run.py`. Everything is written inside the repository folder.

*Why the weather download is slow.* The project downloads about 31 years of daily weather for 20 growing regions from Open-Meteo (ERA5 reanalysis). The free service limits the number of requests per hour, so the code waits and retries. It is kept because weather is the central signal of the research question, ERA5 is the standard reanalysis in agricultural and climate research, and it is the only free source that provides rain, temperature and evapotranspiration at daily frequency for frost, heat and water-balance features.

## What is in the repository

```
README.md  LICENSE  requirements.txt  run.py
docs/        AI_USE.md (declaration of tools)
src/ada/     config.py            every setting in one place (dates, assets, regions, thresholds, seeds)
             data/                data_pull, cleaning, synthetic (fake data for tests and the power analysis)
             prep/                features (weekly), daily (one row per trading day)
             forecast/            models, validation (purged walk-forward splits), walkforward
             evaluate/            strategies (forecast -> portfolio -> returns), evaluation (metrics, bootstrap, Holm), diagnostics
             studies/             daily, regions, interaction_check, structured, stacking, power, sample_size
             report/              plotting (every figure), report (tables), paper_tables (LaTeX), notebook
notebooks/   01_data ... 06_report, one per chapter
tests/       automatic tests on fake data: look-ahead, timing, definitions, the whole pipeline
data/        raw/ (downloaded, snapshot of the open-licence files)  processed/ (rebuilt by code)  README.md (sources and licences)
results/     tables/  figures/  robustness/{nasa,softs3,h13}/  run_time.csv      the evidence behind every number of the paper
paper/       the SIAM-style paper (LaTeX and PDF) and tables/ (written by code)
presentation/  link to the recording (about 15 minutes)
```

Everything in `results/`, `data/processed/` and `paper/tables/` is produced by `run.py`; nothing is edited by hand (requirement 4.11). Settings that change what is run:

| Environment variable | Values | Effect |
|---|---|---|
| `ADA_UNIVERSE` | `ag7` (default), `softs3` | seven assets, or the three softs of the original proposal alone (results in `results/robustness/softs3/`) |
| `ADA_WEATHER_SOURCE` | `era5` (default), `nasa` | main weather source, or the NASA POWER robustness check (results in `results/robustness/nasa/`) |
| `ADA_HORIZON` | `4` (default), `13` | the label looks 4 weeks ahead, or 13 weeks (the check on slow weather effects; results in `results/robustness/h13/`) |
| `ADA_FAST` | `0` (default), `1` | fewer bootstrap draws and no slow models; set by `--fast` |
| `ADA_WORKDIR` | a folder | write `data/` and `results/` there instead of into the repository |

## The design in brief

* **The bet.** Every Friday and for every commodity: long if the volatility-scaled 52-week return is positive, short if negative.
* **The label.** 1 if the bet makes money over the next 4 weeks (weekly analysis) or the next 5 trading days (daily analysis). The models therefore answer "will this trend bet work this time?" (*meta-labelling*).
* **Features.** Prices **P** (8), positioning **C** (5), weather and climate **W** (18), currencies **F** (4), and weather in time **T** (18: the 13-week anomalies weighted by the share of the window inside the critical months of each region, and rain and water balance over 26 and 52 weeks). Feature sets P, PC, PW, PF and PCWF (the four kinds of information and all of them) show what each adds; PWT and PCWFT add T to the weather block and to everything.
* **No look-ahead.** A weather anomaly uses the same calendar weeks of *earlier* years only; a positioning report is used only after its publication; the El Niño index three months after its season. The tests in `tests/` scramble the future and check that no past feature changes.
* **Validation.** Purged expanding walk-forward; 2012-2018 are used to choose models and cells, 2019-2026 are looked at once.
* **Honest sample size.** Overlapping labels are not independent. The *effective* sample size (average uniqueness, López de Prado 2018) is reported beside every row count, and every interval comes from a circular block bootstrap (Politis and Romano 1992); families of tests are Holm-adjusted (Holm 1979).
* **Strategy.** Position = side × model conviction, scaled to 10% volatility per asset, 5 basis points per unit traded, overlapping tranches.

## Data and licences (requirement 4.15)

| Data | Source | Licence | In the repository |
|---|---|---|---|
| Futures prices, exchange rates | Yahoo Finance via `yfinance` | personal and research use, not redistributable | **no**, downloaded by the code |
| Positioning | CFTC Commitments of Traders, legacy futures-only | public | snapshot in `data/raw/` |
| Weather | Open-Meteo, ERA5 reanalysis (Copernicus) | CC BY 4.0 | snapshot in `data/raw/` |
| Weather (robustness) | NASA POWER (MERRA-2) | open | snapshot in `data/raw/` |
| El Niño index | NOAA Climate Prediction Center (RONI) | public | snapshot in `data/raw/` |

Details and file descriptions: [`data/README.md`](data/README.md). The code is under the MIT licence.

## Known limits

* Yahoo currency histories start in December 2003, so the common sample starts in March 2004.
* Futures prices are Yahoo continuous front-month series, not roll-adjusted contract by contract; they can change slightly when downloaded again, which is why the results of the final run are saved in `results/`.
* NASA POWER has no evapotranspiration, so the NASA run has no water-balance features (31 instead of 35 in PCWF, 43 instead of 53 in PCWFT).
* The frost-day feature is blind in Brazil: the 2 C frost threshold is never reached at the ERA5 grid points of the Brazilian coffee, sugar and orange-juice regions (coldest night at Minas Gerais: 2.4 C; July 2021: 3.2 C), so the feature is constant there and the frost season of the crop calendar acts only in Florida and southern Russia (`results/tables/frost_by_region.csv`). A null for coffee frost therefore says the frost was not measurable at this resolution, not that it does not matter.
* The crop calendar is one fixed set of months per region, taken from public crop calendars; real planting and flowering dates shift by weeks from year to year, and a region is a single ERA5 grid point (about 25 km) inside a large growing area. The weights are therefore a coarse picture of when weather matters.
* Memory windows of 52 weeks and a 13-week label shrink the number of independent observations further; the 13-week check uses the four fast models and is a robustness run, not a second main analysis.
* In the daily analysis weather, positioning and El Niño are updated weekly (the latest Friday value).
* Cotton, the fourth soft of the original proposal, was dropped on 10 December 2026, before any result of this design existed, because Yahoo no longer serves its price history.

## Honesty and attribution (requirements 5, 6 and 7.3)

Generative AI (Claude, Anthropic) was used for code; the declaration is [`docs/AI_USE.md`](docs/AI_USE.md), repeated in the appendix of the paper, and every script carries a one-line pointer to it. Published methods are cited in the code and in the paper. No code from other projects, repositories or students was used.

## Where each course requirement is met

| Requirement | Where |
|---|---|
| 4.2, 4.3-4.6 paper, SIAM style, required sections | `paper/` |
| 4.2d recording of about 15 minutes | link in `presentation/README.md` |
| 4.7-4.9 stages runnable alone, one notebook per stage, shared code in modules | `run.py --stage`, `notebooks/`, `src/ada/` |
| 4.10 packages | `requirements.txt` |
| 4.11 every figure and table produced by code | `results/`, `paper/tables/`, built by `python run.py` |
| 4.12 no caches, checkpoints or editor files | `.gitignore` |
| 4.15 data or code and instructions, licences | `data/README.md`, the table above |
| 4.24-4.25 running time and resources | the section "Running time and resources" and `results/run_time.csv` |
| 5 declaration of tools | `docs/AI_USE.md` and the paper's appendix |
| 6 origin of code | `docs/AI_USE.md`, section 4 |
| 7.3 negative results, no adjustment |
