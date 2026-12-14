# Declaration of tools and of code I did not write

**Author:** Viola Brignoli · **Course:** Advanced Data Analytics, HEC Lausanne, autumn 2026
**Requirements met by this file:** 5.1 to 5.4 (declaration of tools), 6.1 to 6.9 (code the student did not write).
The same declaration is the appendix of the paper, and a one-line pointer to it is at the top of every script.

## 1. Summary

Generative AI was used as **coding and writing assistant**. I used one tool family, **Claude (Anthropic)**. No other generative tool or code assistant was used. I remain the author of, and answerable for, everything in this repository (5.4).

| What | Who did it |
|---|---|
| Research question, choice of the commodities, signals and hypotheses, the decision to keep or drop an idea | **Me**|
| All code in `src/`, `run.py`, `tests/`, the six notebooks | **Written by Claude on my instructions**; reviewed, optimized, run and tested by me |
| Running the pipeline on real data, reading the results, deciding what they mean | **Me** |
| README, this file, paper text, presentation script | Drafted by me and reviewed with Claude; every number comes from `results/` and was checked by me |

## 2. What Claude was asked to produce (6.6)

| Part of the repository | What Claude was asked to produce |
|---|---|
| `src/ada/config.py` | One place for every setting: dates, assets, regions, thresholds, feature groups, seeds |
| `src/ada/data/data_pull.py` | Downloads and Completeness checks for prices (Yahoo Finance), positioning (CFTC), weather (Open-Meteo ERA5, NASA POWER), currencies (Yahoo Finance) and the El Niño index (NOAA)|
| `src/ada/data/cleaning.py`, `synthetic.py` | The weekly and daily calendars with the timing rules (no look-ahead); a data-quality report; a generator of fake raw data with an optional planted effect, used by the tests and the power analysis |
| `src/ada/prep/features.py`, `daily.py` | The momentum trade, labels, features of the four signal groups, the weekly and daily datasets |
| `src/ada/forecast/models.py`, `validation.py`, `walkforward.py` | Ridge, lasso, logit, gradient-boosted trees, Gaussian process and LSTM; the purged walk-forward splits; the loop that fits every model year by year |
| `src/ada/evaluate/` | Portfolio construction and transaction costs, performance metrics, block bootstrap, Holm adjustment, PCA and regime diagnostics |
| `src/ada/studies/` | The daily analysis, regional attribution, interaction check, structured model, stacked signals, power analysis and sample-size simulation |
| `src/ada/report/` | Figures and tables of the paper |
| `run.py` | One command that measures the running time of each |
| `tests/` | Automatic tests on fake data (look-ahead, timing, definitions, shapes, the fake-data pipeline) |
| `notebooks/` | One notebook per stage|


## 3. How I checked the AI-written work

* **Tests.** `python -m pytest tests` runs the automatic tests on fake data. They check, among other things, that no feature uses information from after its date (every input series is scrambled in the future and the features must not change), that the timing rules hold, that the walk-forward never trains on a label that ends in the test year, and that the whole pipeline runs from raw files to tables.
* **Planted effects.** The fake-data generator plants an effect of known size; the pipeline must find it (power analysis, `src/ada/studies/power.py`) and must not find one in a world without it.
* **Running and reading.** I ran every stage on the real data, read the logs and the tables, and compared numbers across stages. The running time of every step is in `results/run_time.csv`.


## 4. Code and ideas that are not original

* **No attribution needed (6.2):** published packages used as intended: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `PyTorch`, `yfinance`, `requests`, `joblib`, `jupyterlab`, `pytest`.
* **Course material (6.3):** none reused. If a block of course code is reused, it is marked with the comment `Course material:` at that place.
* **Code from repositories, forums, articles or other people (6.4, 6.5):** **none.** No code was copied from another student's project or from a project of a previous year (6.8). Methods were implemented from their descriptions in the papers below, not from anyone's code:
  * Average uniqueness, purged and embargoed validation: M. López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018, chapters 4 and 7.
  * Circular block bootstrap: D. Politis and J. Romano, "A circular block-resampling procedure for stationary data", in LePage and Billard (eds.), *Exploring the Limits of Bootstrap*, Wiley, 1992.
  * Holm adjustment: S. Holm, "A simple sequentially rejective multiple test procedure", *Scand. J. Statistics* 6, 1979.
  * Commodity currencies and commodity prices: Y.-C. Chen, K. Rogoff and B. Rossi, "Can exchange rates forecast commodity prices?", *QJE* 125, 2010.
  * Time-series momentum: T. Moskowitz, Y. H. Ooi and L. H. Pedersen, "Time series momentum", *JFE* 104, 2012.
* **Generative tools may reproduce existing work without saying so (6.6).** I am responsible for the code regardless.

## 5. Data and their licences (4.15)

`python run.py --stage data` downloads everything that is missing. The Yahoo Finance files are not in the repository (licence); the open-licence files are a committed snapshot of the data behind the results (`data/README.md`).

| Data | Source | Terms of use |
|---|---|---|
| Futures prices | Yahoo Finance via `yfinance` | Personal and research use; Yahoo's terms forbid redistribution, so these files are not in the repository |
| Positioning | CFTC Commitments of Traders, legacy futures-only report (public API) | US government data, public |
| Weather | Open-Meteo Historical Weather API, ERA5 reanalysis (Copernicus Climate Change Service / ECMWF) | Open-Meteo: CC BY 4.0, non-commercial use free; ERA5: Copernicus licence, free use with attribution |
| Weather (robustness) | NASA POWER (MERRA-2) | NASA open data, attribution requested |
| Currencies | Yahoo Finance spot rates | As for prices |
| El Niño index | NOAA Climate Prediction Center (relative ONI) | US government data, public |

The code of this repository is under the MIT licence (`LICENSE`).
