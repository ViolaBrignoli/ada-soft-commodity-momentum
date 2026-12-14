"""
strategies.py
=============

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Turns convictions into portfolios and portfolios into returns.

PORTFOLIO RULE (the same for every strategy, only the conviction differs)

    weight(asset) = side x conviction x (target vol / asset vol) / number of assets

  * side         direction of the momentum trade (+1 long, -1 short)
  * conviction   how much to trust it, in [0, 1] (or [-1, 1] when reversal
                 bets are allowed); plain momentum always has conviction 1
  * target vol / asset vol   equal risk per asset: calmer markets get more capital

A 4-week trade is run as FOUR OVERLAPPING WEEKLY TRANCHES: each Friday a new
tranche is opened, each lasts 4 weeks, so the portfolio holds the average
of the last four weekly target weights. This matches the 4-week horizon of
the labels, avoids one big rebalancing date, and halves the trading.

TIMING: the weight decided at Friday t is applied to the return from Friday
t to Friday t+1 (`ret_next`). No weight ever sees the return it earns.

COSTS: a one-way cost in basis points is charged on every unit of notional
traded (|change in weight|), every week.

Strategies compared
  buy_hold         equal-weight, long-only, all the commodities
  momentum         plain momentum, conviction 1                      (benchmark)
  crowding_rule    momentum scaled down when crowded in its own
                   direction: a hand-made rule, no learning          (benchmark)
  <model>|<fset>|filter   ML conviction clipped to [0, 1]: stay out when doubtful
  <model>|<fset>|signed   ML conviction in [-1, 1]: also bet on reversals
"""

import pandas as pd

from ada import config as cfg


def wide(ds: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    One column of the dataset as a date x asset table on a gap-free weekly
    (Friday) calendar. A week missing from the dataset becomes a row of NaN,
    so that rolling windows always span real calendar weeks.
    """
    w = ds[column].unstack("asset").reindex(columns=cfg.ASSETS)
    full = pd.date_range(w.index.min(), w.index.max(), freq="W-FRI")
    out = w.reindex(full)
    out.index.name = "date"
    return out


def vol_scaled_weights(side: pd.DataFrame, vol: pd.DataFrame, conviction: pd.DataFrame) -> pd.DataFrame:
    w = side * conviction * cfg.TARGET_VOL / vol / len(cfg.ASSETS)
    return w.clip(-cfg.MAX_ASSET_WEIGHT, cfg.MAX_ASSET_WEIGHT)


def tranche_average(weights: pd.DataFrame) -> pd.DataFrame:
    """Average of the last TRANCHES weekly target weights (missing = no position)."""
    return weights.fillna(0.0).rolling(cfg.TRANCHES, min_periods=cfg.TRANCHES).mean()


def run_backtest(weights: pd.DataFrame, ret_next: pd.DataFrame, cost_bps: float = cfg.COST_BPS) -> pd.DataFrame:
    """Weekly gross and net returns, turnover and exposure of a weight table."""
    w = weights.reindex(ret_next.index).fillna(0.0)
    gross = (w * ret_next).sum(axis=1, min_count=1)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    cost = turnover * cost_bps / 1e4
    out = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost,
                        "turnover": turnover, "exposure": w.abs().sum(axis=1)})
    return out.dropna(subset=["net"])


# ---------------------------------------------------------------------------
# Convictions
# ---------------------------------------------------------------------------

def rule_conviction(dir_crowd_z: pd.DataFrame) -> pd.DataFrame:
    """Hand-made overlay: full size when not crowded, zero when crowded at +threshold or more."""
    return (1.0 - dir_crowd_z.clip(lower=0) / cfg.RULE_CROWD_THRESHOLD).clip(0.0, 1.0)


def ml_conviction(pred: pd.DataFrame, model: str, fset: str, mode: str, index: pd.Index) -> pd.DataFrame:
    sub = pred[(pred["model"] == model) & (pred["fset"] == fset)]["conviction"]
    c = sub.unstack("asset").reindex(index=index, columns=cfg.ASSETS)
    return c.clip(lower=0.0) if mode == "filter" else c


def strategy_key(model: str, fset: str, mode: str) -> str:
    return f"{model}|{fset}|{mode}"


def all_strategies(ds: pd.DataFrame, pred: pd.DataFrame, cost_bps: float = cfg.COST_BPS) -> dict[str, pd.DataFrame]:
    """Backtest every benchmark and every (model, feature set, mode) in `pred`."""
    side, vol = wide(ds, "side"), wide(ds, "vol_26")
    ret_next = wide(ds, "ret_next")
    crowd_dir = wide(ds, "dir_crowd_z")

    out = {}
    held = pd.DataFrame(1.0 / len(cfg.ASSETS), index=ret_next.index, columns=cfg.ASSETS)
    out["buy_hold"] = run_backtest(held, ret_next, cost_bps)

    ones = pd.DataFrame(1.0, index=side.index, columns=cfg.ASSETS)
    out["momentum"] = run_backtest(tranche_average(vol_scaled_weights(side, vol, ones)), ret_next, cost_bps)
    out["crowding_rule"] = run_backtest(
        tranche_average(vol_scaled_weights(side, vol, rule_conviction(crowd_dir))), ret_next, cost_bps)

    for (model, fset), _ in pred.groupby(["model", "fset"]):
        for mode in ("filter", "signed"):
            c = ml_conviction(pred, model, fset, mode, side.index)
            w = tranche_average(vol_scaled_weights(side, vol, c))
            out[strategy_key(model, fset, mode)] = run_backtest(w, ret_next, cost_bps)
    return out
