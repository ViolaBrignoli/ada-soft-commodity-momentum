"""
validation.py
=============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Walk-forward splits with purging.

For each test year Y the model is trained only on the past:

  * train = rows whose LABEL was fully known before 1 January of year Y,
            i.e. t1 < Y-01-01. A label looks 4 weeks ahead, so the last
            four weeks of year Y-1 are dropped from training: their labels
            would otherwise overlap the test year (this is the "purge").
  * test  = rows dated in year Y.

The training window expands over time. No embargo after the test set is
needed, because later data is never used for training.

Two period families use the same machinery:
  * DEV  (cfg.DEV_YEARS)  : where models and settings are compared.
  * TEST (cfg.TEST_YEARS) : the final exam, never used for choices.
"""

from typing import Iterator

import numpy as np
import pandas as pd


def purged_expanding_splits(ds: pd.DataFrame, years) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (year, train_positions, test_positions) as integer positions into `ds`."""
    dates = ds.index.get_level_values("date")
    t1 = pd.to_datetime(ds["t1"]).to_numpy()
    labelled = ds["y"].notna().to_numpy()
    for year in years:
        start = np.datetime64(f"{year}-01-01")
        end = np.datetime64(f"{year + 1}-01-01")
        train = np.flatnonzero(labelled & (t1 < start))
        test = np.flatnonzero((dates.to_numpy() >= start) & (dates.to_numpy() < end))
        if len(train) and len(test):
            yield year, train, test
