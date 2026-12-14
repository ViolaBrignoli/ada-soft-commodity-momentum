"""
models.py
=========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

The six forecasting models, behind one common interface, so the walk-forward
loop (walkforward.py) treats them identically.

Every model answers the same question for a momentum trade taken on Friday:
"will it profit over the next 4 weeks?" and returns, for each test row,

    score       the model's raw output (probability, or forecast payoff)
    conviction  a number in [-1, 1] that sizes the bet:
                  > 0  trust the momentum trade, more so the larger it is
                  = 0  stay out
                  < 0  the trade is expected to fail: a reversal bet

How each model turns its output into a conviction
  classifiers (logit, hgb, lstm):  conviction = 2 * p - 1,  p = P(profit)
  regressors  (ridge, lasso):      conviction = forecast / std of the target
  Gaussian process:                conviction = forecast / predictive std
        so the bet shrinks automatically when the model is unsure (far from
        anything it has seen, or noisy). This is the "uncertainty sets the
        position size" idea of the project.

Course link:  ridge/lasso -> regression lectures; logit/hgb -> classification;
              lstm -> deep learning and RNNs; gp -> Gaussian processes.

Reproducibility: every random choice is seeded from config.SEED.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import LassoCV, LogisticRegressionCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from ada import config as cfg

try:                                    # the LSTM is the only part that needs PyTorch
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

FEATURE_CLIP = 5.0                      # standardised features are clipped to +-5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def standardise(train_x: pd.DataFrame, *others: pd.DataFrame) -> list[np.ndarray]:
    """Fit the scaler on the TRAINING rows only, apply it to everything, clip outliers."""
    scaler = StandardScaler().fit(train_x)
    return [np.clip(scaler.transform(x), -FEATURE_CLIP, FEATURE_CLIP) for x in (train_x, *others)]


def n_series(train: pd.DataFrame) -> int:
    """
    Number of time series in a training set: 4 commodities, or 12 (commodity x lookback) when stacked.
    Frames without an "asset" index level (the independent rows of sample_size.py) count as the 4 commodities.
    """
    if "asset" not in train.index.names:
        return len(cfg.ASSETS)
    return int(train.index.get_level_values("asset").nunique())


def inner_cv(train: pd.DataFrame | None = None) -> TimeSeriesSplit:
    """
    Time-ordered CV used only to pick penalties INSIDE the training window.
    Rows are ordered by date, so one date holds n_series rows; the gap separates the folds by the
    label horizon (4 weeks, or the 5 trading days of the daily dataset, which says so in its column
    horizon_rows), so no label overlaps a neighbouring fold.
    """
    n = len(cfg.ASSETS) if train is None else n_series(train)
    horizon = int(train["horizon_rows"].iloc[0]) if train is not None and "horizon_rows" in train else cfg.LABEL_HORIZON
    return TimeSeriesSplit(n_splits=4, gap=n * horizon)


def _output(index, score, conviction) -> pd.DataFrame:
    return pd.DataFrame({"score": score, "conviction": np.clip(conviction, -1, 1)}, index=index)


class Model:
    name = "base"
    kind = "clf"        # "clf": score is P(profit); "reg": score is a forecast payoff

    def fit_predict(self, train, test, feats, context=None) -> pd.DataFrame:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Linear models (regression lectures)
# ---------------------------------------------------------------------------

class RidgeModel(Model):
    """Ridge regression of the payoff; the penalty is chosen by time-ordered CV."""
    name, kind = "ridge", "reg"

    def fit_predict(self, train, test, feats, context=None):
        x_tr, x_te = standardise(train[feats], test[feats])
        y = train["z_payoff"].to_numpy()
        model = RidgeCV(alphas=np.logspace(-1, 4, 20), cv=inner_cv(train)).fit(x_tr, y)
        mu = model.predict(x_te)
        return _output(test.index, mu, mu / y.std())


class LassoModel(Model):
    """Lasso: like ridge, but can switch features off completely."""
    name, kind = "lasso", "reg"

    def fit_predict(self, train, test, feats, context=None):
        x_tr, x_te = standardise(train[feats], test[feats])
        y = train["z_payoff"].to_numpy()
        model = LassoCV(alphas=np.logspace(-3, 0, 25), cv=inner_cv(train), max_iter=20000).fit(x_tr, y)
        mu = model.predict(x_te)
        return _output(test.index, mu, mu / y.std())


# ---------------------------------------------------------------------------
# Classifiers (classification lectures)
# ---------------------------------------------------------------------------

class LogitModel(Model):
    """L2-penalised logistic regression of 'the momentum trade profits'."""
    name, kind = "logit", "clf"

    def fit_predict(self, train, test, feats, context=None):
        x_tr, x_te = standardise(train[feats], test[feats])
        y = train["y"].astype(int).to_numpy()
        model = LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=inner_cv(train),
                                     scoring="neg_log_loss", max_iter=2000).fit(x_tr, y)
        p = model.predict_proba(x_te)[:, 1]
        return _output(test.index, p, 2 * p - 1)


class HGBModel(Model):
    """
    Gradient-boosted shallow trees. The settings are fixed and conservative
    (depth 3, small learning rate, strong leaf-size and L2 regularisation),
    not tuned: with about 3,000 noisy training rows, tuning would mostly
    fit noise.
    """
    name, kind = "hgb", "clf"

    def fit_predict(self, train, test, feats, context=None):
        y = train["y"].astype(int).to_numpy()
        model = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=40,
            l2_regularization=1.0, random_state=cfg.SEED).fit(train[feats], y)
        p = model.predict_proba(test[feats])[:, 1]
        return _output(test.index, p, 2 * p - 1)


# ---------------------------------------------------------------------------
# Gaussian process (Gaussian-process lecture)
# ---------------------------------------------------------------------------

class GPModel(Model):
    """
    Gaussian-process regression of the payoff.

    Exact GPs cost O(n^3), so: (1) the kernel hyper-parameters are fitted on
    a random subsample of 600 training rows; (2) the final fit then uses the
    most recent 1,500 rows with those hyper-parameters held fixed (1,500 x n_series / 4 when the
    training set stacks several lookbacks, so the same span of weeks is kept). The kernel
    is a smooth RBF plus a white-noise term, so the predictive standard
    deviation contains the (large) irreducible noise and grows where the
    model has seen little data.
    """
    name, kind = "gp", "reg"
    n_hyper, n_fit = 600, 1500

    def fit_predict(self, train, test, feats, context=None):
        x_tr, x_te = standardise(train[feats], test[feats])
        y = train["z_payoff"].to_numpy()
        rng = np.random.default_rng(cfg.SEED)

        kernel = (ConstantKernel(0.3, (1e-3, 10.0)) * RBF(5.0, (0.5, 100.0))
                  + WhiteKernel(0.8, (0.05, 2.0)))
        sub = rng.choice(len(x_tr), size=min(len(x_tr), self.n_hyper), replace=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tuned = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                             random_state=cfg.SEED).fit(x_tr[sub], y[sub])
            n_fit = int(self.n_fit * n_series(train) / len(cfg.ASSETS))
            recent = slice(max(0, len(x_tr) - n_fit), len(x_tr))
            gp = GaussianProcessRegressor(kernel=tuned.kernel_, optimizer=None,
                                          normalize_y=True).fit(x_tr[recent], y[recent])
            mu, sd = gp.predict(x_te, return_std=True)
        return _output(test.index, mu, mu / sd)


# ---------------------------------------------------------------------------
# LSTM (deep-learning lectures; needs PyTorch)
# ---------------------------------------------------------------------------

def build_windows(values: np.ndarray, asset_codes: np.ndarray, rows: np.ndarray, seq_len: int) -> np.ndarray:
    """
    Cut the last `seq_len` weeks of features ending at each requested row.

    `values` must be ordered asset by asset, chronologically inside each
    asset. A window never crosses into another asset; where fewer than
    `seq_len` weeks exist, the start of the window is padded with zeros
    (the standardised mean). Only rows up to and including the target row
    are used, so a window contains no future information.
    """
    n = len(values)
    block_start = np.zeros(n, dtype=int)
    for i in range(1, n):
        block_start[i] = i if asset_codes[i] != asset_codes[i - 1] else block_start[i - 1]
    out = np.zeros((len(rows), seq_len, values.shape[1]), dtype=np.float32)
    for k, r in enumerate(rows):
        lo = max(block_start[r], r - seq_len + 1)
        window = values[lo:r + 1]
        out[k, seq_len - len(window):] = window
    return out


if HAS_TORCH:
    class _LSTMNet(nn.Module):
        def __init__(self, n_features: int, hidden: int, dropout: float = 0.2):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1, :])).squeeze(-1)


class LSTMModel(Model):
    """
    A small LSTM reading the last 26 weeks of features of one commodity and
    outputting P(the momentum trade profits). The last 15% of the training
    period (in time) is held out for early stopping; the prediction is the
    average over several random seeds, which stabilises a noisy model.
    """
    name, kind = "lstm", "clf"

    def __init__(self, seq_len=26, hidden=16, seeds=(0, 1, 2), max_epochs=40,
                 patience=6, lr=3e-3, batch=128):
        self.seq_len, self.hidden, self.seeds = seq_len, hidden, seeds
        self.max_epochs, self.patience, self.lr, self.batch = max_epochs, patience, lr, batch

    def _train_one(self, x_tr, y_tr, x_va, y_va, x_te, seed):
        torch.manual_seed(seed)
        net = _LSTMNet(x_tr.shape[2], self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-3)
        loss_fn = nn.BCEWithLogitsLoss()
        x_tr, y_tr = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
        x_va, y_va, x_te = torch.from_numpy(x_va), torch.from_numpy(y_va), torch.from_numpy(x_te)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.max_epochs):
            net.train()
            order = torch.randperm(len(x_tr))
            for i in range(0, len(order), self.batch):
                idx = order[i:i + self.batch]
                opt.zero_grad()
                loss_fn(net(x_tr[idx]), y_tr[idx]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = loss_fn(net(x_va), y_va).item()
            if val < best - 1e-4:
                best, bad = val, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            return torch.sigmoid(net(x_te)).numpy()

    def fit_predict(self, train, test, feats, context=None):
        if not HAS_TORCH:
            raise ImportError("PyTorch is not installed; install it (see requirements.txt) to run the LSTM.")
        if context is None:
            raise ValueError("The LSTM needs the full dataset as `context` to look back in time.")

        ctx = context.sort_index(level=["asset", "date"])
        scaler = StandardScaler().fit(train[feats])
        values = np.clip(scaler.transform(ctx[feats]), -FEATURE_CLIP, FEATURE_CLIP).astype(np.float32)
        codes = pd.factorize(ctx.index.get_level_values("asset"))[0]
        position = pd.Series(np.arange(len(ctx)), index=ctx.index)
        rows_tr = position.reindex(train.index).to_numpy()
        rows_te = position.reindex(test.index).to_numpy()

        x_all = build_windows(values, codes, rows_tr, self.seq_len)
        x_te = build_windows(values, codes, rows_te, self.seq_len)
        y_all = train["y"].to_numpy(dtype=np.float32)
        n_val = int(0.15 * len(x_all))                    # last 15% in time, for early stopping
        x_tr, y_tr, x_va, y_va = x_all[:-n_val], y_all[:-n_val], x_all[-n_val:], y_all[-n_val:]

        p = np.mean([self._train_one(x_tr, y_tr, x_va, y_va, x_te, s) for s in self.seeds], axis=0)
        return _output(test.index, p, 2 * p - 1)


# ---------------------------------------------------------------------------

REGISTRY = {"ridge": RidgeModel, "lasso": LassoModel, "logit": LogitModel,
            "hgb": HGBModel, "gp": GPModel, "lstm": LSTMModel}


def make_model(name: str) -> Model:
    return REGISTRY[name]()
