"""Metrics and uncertainty.

WAPE  = sum|y_hat - y| / sum y              (primary; scale-free, robust to low days)
Bias  = sum(y_hat - y) / sum y              (signed; negative = under-forecast)
MAE, RMSE in trips/day.
Confidence intervals: moving-block bootstrap over days (block = 7 days) so weekly
autocorrelation in errors is preserved; all segments of a day are resampled together.
"""
import numpy as np
import pandas as pd


def metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    return {"WAPE": np.abs(e).sum() / y.sum(), "Bias": e.sum() / y.sum(),
            "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "n": len(y)}


def _daily(pred):
    g = pred.assign(ae=(pred.yhat - pred.y).abs()).groupby("date")[["ae", "y"]].sum().sort_index()
    return g["ae"].to_numpy(), g["y"].to_numpy(), list(g.index)


def _block_idx(n, block, rng, n_boot):
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, k))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


def bootstrap_wape_diff(pred_a: pd.DataFrame, pred_b: pd.DataFrame, n_boot=2000, block=7, seed=0):
    """CI for WAPE(b) - WAPE(a) via moving-block bootstrap over days.
    If both frames cover the same days (two models, one window) the resampling is paired."""
    rng = np.random.default_rng(seed)
    aa, ya, da = _daily(pred_a)
    ab, yb, db = _daily(pred_b)
    ia = _block_idx(len(aa), block, rng, n_boot)
    ib = ia if da == db else _block_idx(len(ab), block, rng, n_boot)
    diffs = ab[ib].sum(1) / yb[ib].sum(1) - aa[ia].sum(1) / ya[ia].sum(1)
    point = ab.sum() / yb.sum() - aa.sum() / ya.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, lo, hi


def bootstrap_wape_ci(pred: pd.DataFrame, n_boot=2000, block=7, seed=0):
    rng = np.random.default_rng(seed)
    a, y, _ = _daily(pred)
    i = _block_idx(len(a), block, rng, n_boot)
    return np.percentile(a[i].sum(1) / y[i].sum(1), [2.5, 97.5])
