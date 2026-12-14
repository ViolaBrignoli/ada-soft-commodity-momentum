"""
test_priced_in.py
=================

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in AI_USE.md and in the appendix of the paper).

Checks of the 'is weather already in the price?' study (ada.studies.priced_in) on FAKE data.
  * forward returns are scaled by volatility and left missing where the rows are not exactly h weeks apart;
  * weather built from the past return of the same window shows up as a strong link with the past and none with the
    future, and the time-shift null says so;
  * weather unrelated to prices is not flagged.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ada import config as cfg                      # noqa: E402
from ada.studies import priced_in as pi            # noqa: E402


def fake_panel(linked: bool, weeks: int = 520, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", periods=weeks, freq="W-FRI")
    frames = []
    for asset in cfg.ASSETS:
        r = pd.Series(rng.normal(0, 0.03, weeks))
        d = pd.DataFrame({"date": dates, "asset": asset, "price": 100 * np.exp(r.cumsum()), "vol_26": 0.03 * np.sqrt(52)})
        for k in pi.WINDOWS:
            past = r.rolling(k).sum() / (0.03 * np.sqrt(k))
            d[f"mom_{k}"] = past
            for v in pi.VARIABLES:
                noise = rng.normal(0, 1, weeks)
                d[f"{v}_z_{k}"] = (0.8 * past + 0.6 * noise) if linked else noise
        frames.append(d.dropna())
    return pd.concat(frames, ignore_index=True)


def test_forward_returns_are_scaled_and_need_consecutive_weeks():
    panel = pi.build_panel(fake_panel(linked=False).set_index(["date", "asset"]))
    one = panel[panel["asset"] == cfg.ASSETS[0]].reset_index(drop=True)
    expected = np.log(one["price"].shift(-4) / one["price"]) / (one["vol_26"] * np.sqrt(4 / 52))
    ok = one["fwd_4"].notna()
    assert ok.sum() == len(one) - 4 and np.allclose(one.loc[ok, "fwd_4"], expected[ok])
    gappy = fake_panel(linked=False)
    gappy = gappy.drop(gappy.index[gappy["asset"] == cfg.ASSETS[0]][100])            # one missing week
    p = pi.build_panel(gappy.set_index(["date", "asset"]))
    a = p[p["asset"] == cfg.ASSETS[0]]
    assert a["fwd_4"].isna().sum() > 4                                                # the rows before the gap lose their outcome


def test_link_with_the_past_is_found_and_unrelated_weather_is_not():
    for linked in (True, False):
        panel = pi.build_panel(fake_panel(linked).set_index(["date", "asset"]))
        _, summary = pi.analyse(panel, draws=60, shifts=120)
        s = summary[summary["window_weeks"] == 13].set_index("link")
        if linked:
            assert s.loc["past 13 weeks", "mean_abs_rho"] > 0.5 and s.loc["past 13 weeks", "p_shift"] < 0.05
            assert s.loc["next 4 weeks", "mean_abs_rho"] < 0.3
        else:
            assert s.loc["past 13 weeks", "p_shift"] > 0.05


if __name__ == "__main__":
    test_forward_returns_are_scaled_and_need_consecutive_weeks()
    test_link_with_the_past_is_found_and_unrelated_weather_is_not()
    print("ok")
