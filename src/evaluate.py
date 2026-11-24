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


def bootstrap_error_ci(pred: pd.DataFrame, reference: pd.DataFrame | None = None,
                       n_boot=2000, block=7, seed=0, min_blocks=4):
    """WAPE and bias intervals, or paired intervals for pred minus reference.

    Absolute errors are computed per segment before pooling over days. Paired
    comparisons require identical date/segment keys and actuals. At least four
    block lengths are required by default; shorter windows retain point estimates
    in the calling analysis but have no interval. All segments share each draw.
    """
    if block < 1 or min_blocks < 1 or n_boot < 1:
        raise ValueError("block, min_blocks and n_boot must be positive")

    def prepare(frame):
        if frame.empty or frame.duplicated(["date", "segment"]).any():
            raise ValueError("Predictions must have unique, nonempty date/segment keys")
        frame = frame.sort_values(["date", "segment"]).reset_index(drop=True)
        values = frame[["y", "yhat"]].to_numpy(float)
        if not np.isfinite(values).all() or (frame.y < 0).any() or frame.y.sum() <= 0:
            raise ValueError("Predictions must be finite with non-negative actuals and a positive total")
        return frame

    pred = prepare(pred)
    if reference is not None:
        reference = prepare(reference)
        if not pred[["date", "segment", "y"]].equals(reference[["date", "segment", "y"]]):
            raise ValueError("Paired comparisons require identical keys and actuals")

    def daily_errors(frame):
        return (frame.assign(ae=(frame.yhat - frame.y).abs(), error=frame.yhat - frame.y)
                .groupby("date")[["ae", "error", "y"]].sum().sort_index())

    daily = daily_errors(pred)
    daily.index = pd.DatetimeIndex(daily.index).as_unit("ns")
    if not daily.index.equals(pd.date_range(daily.index.min(), daily.index.max(), freq="D")):
        raise ValueError("Block bootstrap requires consecutive daily observations")
    if len(daily) < min_blocks * block:
        return {"WAPE_lo": np.nan, "WAPE_hi": np.nan,
                "Bias_lo": np.nan, "Bias_hi": np.nan,
                "ci_status": "insufficient_days", "bootstrap_resamples": 0}
    idx = _block_idx(len(daily), block, np.random.default_rng(seed), n_boot)
    denominator = daily.y.to_numpy()[idx].sum(axis=1)
    samples = {}
    reference_daily = daily_errors(reference) if reference is not None else None
    for metric, column in [("WAPE", "ae"), ("Bias", "error")]:
        numerator = daily[column].to_numpy()
        if reference_daily is not None:
            numerator = numerator - reference_daily[column].to_numpy()
        samples[metric] = numerator[idx].sum(axis=1) / denominator
    out = {"ci_status": "estimated", "bootstrap_resamples": n_boot}
    for metric, values in samples.items():
        out[f"{metric}_lo"], out[f"{metric}_hi"] = np.percentile(values, [2.5, 97.5])
    return out
