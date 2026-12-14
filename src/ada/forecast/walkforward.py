"""
walkforward.py
==============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Stage 3: fits every model on every feature set, year by year, always on the
past only, and saves the out-of-sample predictions.

For each model x feature set and each test year Y (DEV years 2012-2018, then
TEST years 2019-2026) the model is refitted on all rows whose labels were
known before 1 January of Y (see validation.py) and then predicts the rows of
year Y. Nothing predicted here was ever seen in training.

TWO TRAINING REGIMES (same models, same years, same test rows)
  primary   the models are trained on the pre-registered trade only (side = sign of the 52-week
            momentum): data/processed/<variant>/dataset.csv. Output: data/processed/<variant>/predictions.csv
  stacked   the models are trained on the same trade under 13-, 26- and 52-week momentum
            (data/processed/<variant>/dataset_stacked.csv, one extra feature telling the model which lookback
            a row belongs to) and then score ONLY the 52-week trades of the test year. The test rows,
            the labels and every downstream test are therefore the same as in the primary regime; only
            the training set differs. Output: data/processed/<variant>/predictions_stacked.csv (see stacking.py)

Output: one row per (date, asset, model, feature set) with the columns  score, conviction, fold.

Run:
    python -m ada.forecast.walkforward                       # primary regime, everything (see README for run time)
    python -m ada.forecast.walkforward --models logit hgb    # a subset
    python -m ada.forecast.walkforward --quick               # fast models only (no GP, no LSTM)
    python -m ada.forecast.walkforward --regime stacked      # the stacked regime
"""

import argparse
import time
import warnings

import pandas as pd

from ada import config as cfg
from ada.prep import features
from ada.forecast import models
from ada.forecast import validation


def run(model_names, feature_sets, years, ds: pd.DataFrame, verbose: bool = True,
        score_signal: int | None = None, extra_features=()) -> pd.DataFrame:
    """
    Walk-forward forecasts. With `score_signal` set, `ds` is the stacked dataset: the models train on
    every row it holds (labels known before the test year) but only the rows with signal == score_signal
    are scored, and the output is indexed by (date, commodity) exactly like the primary regime.
    """
    results = []
    for name in model_names:
        for fset in feature_sets:
            feats = list(cfg.FEATURE_SETS[fset]) + list(extra_features)
            started = time.time()
            for year, train_pos, test_pos in validation.purged_expanding_splits(ds, years):
                if score_signal is not None:
                    test_pos = test_pos[ds["signal"].to_numpy()[test_pos] == score_signal]
                    if not len(test_pos):
                        continue
                model = models.make_model(name)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out = model.fit_predict(ds.iloc[train_pos], ds.iloc[test_pos], feats, context=ds)
                if score_signal is not None:                      # "cocoa|52" -> "cocoa"
                    out.index = pd.MultiIndex.from_arrays(
                        [out.index.get_level_values("date"),
                         ds["base_asset"].iloc[test_pos].to_numpy()], names=["date", "asset"])
                out["model"], out["fset"], out["fold"] = name, fset, year
                results.append(out)
            if verbose:
                print(f"  {name:6s} {fset:3s} done in {time.time() - started:5.1f}s", flush=True)
    return pd.concat(results)


def forecast(regime: str = "primary", names=None, fsets=None, verbose: bool = True) -> pd.DataFrame:
    """
    Stage 3 in one call (used by `python -m ada.forecast.walkforward`, by run.py and by notebook 3): load the prepared
    dataset of the regime, run the walk-forward over the development and test years and save the forecasts in
    data/processed/<variant>/ (predictions.csv, or predictions_stacked.csv for the stacked regime).
    """
    names = [m for m in (names or models.REGISTRY)]
    if "lstm" in names and not models.HAS_TORCH:
        print("PyTorch not found: skipping the LSTM. Install it to include it.")
        names.remove("lstm")
    fsets = list(fsets or (cfg.CORE_SETS if regime == "stacked" else cfg.FEATURE_SETS))   # the stacked regime checks H1 only
    years = cfg.DEV_YEARS + cfg.TEST_YEARS
    if regime == "primary":
        ds = features.load_dataset()
        print(f"Walk-forward (primary regime) on {len(ds)} rows; models: {names}; feature sets: {fsets}")
        pred = run(names, fsets, years, ds, verbose)
        out_name = "predictions.csv"
    else:
        ds = features.load_stacked_dataset()
        print(f"Walk-forward (stacked regime) on {len(ds)} rows ({len(cfg.STACK_LOOKBACKS)} lookbacks); "
              f"models: {names}; feature sets: {fsets}")
        pred = run(names, fsets, years, ds, verbose, score_signal=cfg.PRIMARY_LOOKBACK,
                   extra_features=cfg.STACK_EXTRA_FEATURES)
        out_name = "predictions_stacked.csv"
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_csv(cfg.PROCESSED_DIR / out_name)
    print(f"Saved {out_name} in {cfg.PROCESSED_DIR.relative_to(cfg.WORK)} ({len(pred)} rows)")
    return pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(models.REGISTRY))
    parser.add_argument("--fsets", nargs="+", default=None, help="feature sets (default: all; the core ones for the stacked regime)")
    parser.add_argument("--quick", action="store_true", help="skip the slow models (gp, lstm)")
    parser.add_argument("--regime", choices=["primary", "stacked"], default="primary",
                        help="train on the 52-week trade only (default) or on the stacked lookbacks")
    args = parser.parse_args()
    names = [m for m in args.models if not (args.quick and m in ("gp", "lstm"))]
    forecast(args.regime, names, args.fsets)


if __name__ == "__main__":
    main()
