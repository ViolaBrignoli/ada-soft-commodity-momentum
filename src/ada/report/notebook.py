"""
notebook.py
===========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

The few lines that all six notebooks share live here (course requirement 4.9: code used in more than one place is
a module, not a copy): the pandas display options and one line saying what the notebook is about to run.
"""

import pandas as pd

from ada import config as cfg


def setup() -> None:
    pd.set_option("display.precision", 3)
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 30)
    mode = "QUICK check (ADA_FAST=1, not the final numbers)" if cfg.FAST else "full run"
    print(f"Project folder: {cfg.ROOT.name} | variant: {cfg.VARIANT} | weather: {cfg.WEATHER_SOURCE} | {mode}")
