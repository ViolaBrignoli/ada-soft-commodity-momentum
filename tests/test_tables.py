"""
test_tables.py
==============

The LaTeX tables of the paper: every row must end with the LaTeX row terminator, and the tables that belong to the
weather-in-time design (the H3 table and the crop-calendar table) must build from result files of the right shape.
No data, no model: the result files are small tables written by the test.

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).
"""

import tempfile

import numpy as np
import pandas as pd

from ada import config as cfg
from ada.report import paper_tables as pt
from test_pipeline import use_workdir


def _body_rows(latex: str) -> list[str]:
    """The rows of the tabular body: everything between \\toprule and \\bottomrule that is not a rule."""
    lines = [l.strip() for l in latex.splitlines()]
    inside = lines[lines.index("\\toprule") + 1: lines.index("\\bottomrule")]
    return [l for l in inside if l and not l.startswith("\\midrule") and not l.startswith("\\cmidrule")]


def _fake_results() -> None:
    use_workdir(tempfile.mkdtemp(prefix="ada_tables_"))
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    models = ["ridge", "logit"]
    q = pd.DataFrame([{"model": m, "fset": f, "auc": 0.5 + 0.05 * rng.random(), "n": 1988}
                      for m in models for f in ["P", "PC", "PW", "PF", "PCWF", "PWT", "PCWFT"]])
    q.to_csv(cfg.TABLE_DIR / "forecast_quality_test.csv", index=False)
    comp = []
    for m in models:
        for name in [f"{cfg.TIME_SET} minus {cfg.TIME_BASE_SET}", "PCWFT minus PCWF"]:
            comp.append({"model": m, "comparison": name, "auc_diff": rng.normal(0, 0.01), "ci_low": -0.02, "ci_high": 0.02, "p_value": 0.5})
    pd.DataFrame(comp).to_csv(cfg.TABLE_DIR / "auc_difference_tests_test.csv", index=False)


def test_h3_table_builds_and_every_row_is_terminated():
    _fake_results()
    latex = pt.table_time()
    rows = _body_rows(latex)
    header_rows = [r for r in rows if r.startswith("Model &") or r.startswith("&")]
    data_rows = [r for r in rows if r not in header_rows]
    assert len(data_rows) == 2                                   # ridge and logit
    assert all(r.endswith("\\\\") and not r.endswith("\\\\\\") for r in rows)
    # nine columns in every data row: model, four AUCs, three H3 cells, one full-model difference
    assert all(r.count("&") == 8 for r in data_rows)
    assert "PWT" in latex and "PCWFT" in latex


def test_calendar_table_lists_every_feature_region_once_with_its_months():
    latex = pt.table_calendar()
    rows = _body_rows(latex)[1:]                                 # the first body row is the header
    regions = [r for r in cfg.CROP_CALENDAR if r in cfg.FEATURE_REGIONS]
    assert len(rows) == len(regions) == 13
    assert all(r.endswith("\\\\") and r.count("&") == 2 for r in rows)
    # growth months are typeset in bold, one letter per calendar month in both cells
    first = rows[0].split("&")[1]
    assert first.count("\\textbf") + first.count("\\textcolor") == 12


def test_frost_table_reports_regions_where_the_threshold_never_triggers():
    use_workdir(tempfile.mkdtemp(prefix="ada_tables_"))
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"region": "minas_gerais_coffee", "commodity": "coffee", "frost_days": 0, "weeks_with_frost": 0, "weeks": 1651,
         "coldest_night_C": 2.4, "coldest_night_jul2021_C": 3.2},
        {"region": "florida_orange_juice", "commodity": "orange_juice", "frost_days": 67, "weeks_with_frost": 41, "weeks": 1651,
         "coldest_night_C": -4.1, "coldest_night_jul2021_C": 19.0}]).to_csv(cfg.TABLE_DIR / "frost_by_region.csv", index=False)
    rows = _body_rows(pt.table_frost())[1:]
    assert len(rows) == 2 and all(r.endswith("\\\\") and r.count("&") == 4 for r in rows)
    assert rows[0].startswith("minas gerais coffee & 0 & 0 &") and "2.4" in rows[0]
    assert "$-$4.1" in rows[1]


def test_frost_by_region_table_counts_from_the_weekly_and_the_daily_weather():
    from ada.report import report
    use_workdir(tempfile.mkdtemp(prefix="ada_frost_"))
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    regions = list(cfg.FEATURE_REGIONS)
    days = pd.date_range("2021-06-28", "2021-08-01", freq="D")
    daily = pd.DataFrame([{"date": d, "region": r, "temperature_2m_min": 10.0} for r in regions for d in days])
    daily.loc[(daily["region"] == regions[0]) & (daily["date"] == "2021-07-20"), "temperature_2m_min"] = -1.5
    daily.to_csv(cfg.RAW_DIR / "weather_daily.csv", index=False)
    weekly = pd.DataFrame([{"date": d, "region": r, "frost_days": 0.0} for r in regions for d in pd.date_range("2021-07-02", periods=5, freq="W-FRI")])
    weekly.loc[(weekly["region"] == regions[0]) & (weekly["date"] == "2021-07-23"), "frost_days"] = 1.0
    weekly.to_csv(cfg.PROCESSED_DIR / "weekly_weather.csv", index=False)
    t = report.frost_by_region_table()
    assert t.loc[regions[0], "frost_days"] == 1 and t.loc[regions[0], "weeks_with_frost"] == 1
    assert t.loc[regions[0], "coldest_night_jul2021_C"] == -1.5 and t.loc[regions[1], "frost_days"] == 0
    assert (t["weeks"] == 5).all() and len(t) == len(regions)
