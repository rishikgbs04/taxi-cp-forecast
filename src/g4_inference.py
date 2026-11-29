"""Calendar-preserving, independent-arm Gate 4 block-bootstrap inference."""
import numpy as np
import pandas as pd

from coverage_simulation import block_totals
from panel import GROUPS, OUTAGES

METRICS = ("H1_WAPE", "H1_Bias", "H2_WAPE", "H2_Bias",
           "adjacent_minus_outside_WAPE", "adjacent_minus_outside_Bias")
COMPONENT_GROUPS = ("all", *GROUPS)
PRIMARY_MODELS = ("Weekday mean", "LightGBM")


def daily_components(predictions, dates, groups):
    """Pool errors after taking per-unit absolutes; retain zero outage slots."""
    frame = predictions.copy()
    dates = pd.DatetimeIndex(dates).as_unit("ns")
    frame["date"] = pd.to_datetime(frame.date)
    if (len(dates) == 0 or not dates.equals(pd.date_range(dates.min(), dates.max()))
            or set(groups.values()) != set(GROUPS)):
        raise ValueError("Require consecutive calendar dates and all exposure groups")
    if frame.empty or frame.duplicated(["date", "segment"]).any():
        raise ValueError("Predictions must have unique nonempty date/unit keys")
    eligible = dates.difference(OUTAGES)
    keys = pd.MultiIndex.from_product([eligible, list(groups)], names=["date", "segment"])
    observed = pd.MultiIndex.from_frame(frame[["date", "segment"]])
    if len(keys) != len(observed) or not keys.difference(observed).empty:
        raise ValueError("Every eligible date requires every fixed unit; outages must be excluded")
    values = frame[["y", "yhat"]].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Actuals and forecasts must be finite and nonnegative")
    mapped = frame.segment.map(groups)
    if "exposure" in frame and not frame.exposure.equals(mapped):
        raise ValueError("Forecast exposure differs from the fixed mapping")
    frame["exposure"] = mapped
    frame["error"] = frame.yhat - frame.y
    frame["ae"] = frame.error.abs()
    components = np.concatenate([
        (frame if group == "all" else frame[frame.exposure == group])
        .groupby("date")[["y", "ae", "error"]].sum().reindex(dates, fill_value=0).to_numpy()
        for group in COMPONENT_GROUPS
    ], axis=1)
    if (components.sum(axis=0)[::3] <= 0).any():
        raise ValueError("Every pooled exposure group needs a positive actual total")
    return components


def scores(totals):
    totals = np.asarray(totals, dtype=float)
    if totals.shape[-1] != 12 or (totals[..., ::3] <= 0).any():
        raise ValueError("Bootstrap totals require positive group denominators")
    ratios = [totals[..., i + 1:i + 3] / totals[..., i:i + 1] for i in range(0, 12, 3)]
    return np.concatenate([ratios[0], ratios[1] - ratios[3], ratios[2] - ratios[3]], axis=-1)


def contrast(control, treatment, block=28, resamples=2000, seed=20261124):
    """Return point, percentile bounds and draws; all units share each day draw."""
    control, treatment = np.asarray(control, float), np.asarray(treatment, float)
    if (control.shape != treatment.shape or control.ndim != 2 or control.shape[1] != 12
            or not np.isfinite(control).all() or not np.isfinite(treatment).all()
            or resamples < 2 or block < 1):
        raise ValueError("Require equal finite daily component arrays and valid bootstrap settings")
    point = scores(treatment.sum(axis=0)) - scores(control.sum(axis=0))
    if len(control) < 28:
        return point, np.full((2, 6), np.nan), None
    rng = np.random.default_rng(seed)
    a = block_totals(control, block, rng, resamples)
    b = block_totals(treatment, block, rng, resamples)
    draws = scores(b) - scores(a)
    return point, np.quantile(draws, [0.025, 0.975], axis=0), draws


def holm(pvalues):
    """Holm step-down adjusted p-values, returned in the original cell order."""
    pvalues = np.asarray(pvalues, float)
    if pvalues.ndim != 1 or not np.isfinite(pvalues).all() or ((pvalues < 0) | (pvalues > 1)).any():
        raise ValueError("Require finite p-values between zero and one")
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(len(pvalues))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(pvalues[order] * np.arange(len(order), 0, -1)))
    return adjusted


def holm_intervals(draws, alpha=0.05):
    """Compatible directional Holm bounds, with alpha/2 allocated to each tail.

    Strassburger/Bretz short-cut bounds: when some hypotheses remain, rejected
    lower bounds are zero (open) and remaining bounds use alpha / remaining.
    When all reject, use conservative equal-weight local bounds. Apply the
    construction to both signs at alpha/2, giving joint 1-alpha intervals.
    Percentile-tail p-values are approximate bootstrap tests, with +1 MC correction.
    """
    draws = np.asarray(draws, float)
    if draws.ndim != 2 or draws.shape[1] != 4 or not np.isfinite(draws).all():
        raise ValueError("Exactly four finite primary-cell bootstrap columns are required")
    if not 0 < alpha < 1:
        raise ValueError("Require 0 < alpha < 1")

    def lower(samples):
        raw = (1 + (samples <= 0).sum(axis=0)) / (len(samples) + 1)
        adjusted = holm(raw)
        rejected = adjusted <= alpha / 2
        remaining = int((~rejected).sum())
        if remaining:
            bounds = np.minimum(0, np.quantile(samples, alpha / (2 * remaining), axis=0))
            bounds[rejected] = 0.0
        else:
            bounds = np.maximum(0, np.quantile(samples, alpha / (2 * samples.shape[1]), axis=0))
        return bounds, rejected & (bounds == 0), raw, adjusted

    lo, lo_open, positive, positive_adjusted = lower(draws)
    negative_lo, hi_open, negative, negative_adjusted = lower(-draws)
    hi = -negative_lo
    two_sided = np.minimum(1, 2 * np.minimum(positive, negative))
    return {"adjusted_lo": lo, "adjusted_hi": hi, "lo_open": lo_open, "hi_open": hi_open,
            "p_raw": two_sided, "p_holm": holm(two_sided),
            "p_positive_holm": positive_adjusted, "p_negative_holm": negative_adjusted}


def decision(lo, hi, lo_open=False, hi_open=False, margin=0.02):
    if not np.isfinite([lo, hi]).all() or lo > hi:
        return "cannot tell"
    if lo > 0 or (lo == 0 and lo_open):
        return "supported, small" if hi <= margin else "supported"
    if hi < 0 or (hi == 0 and hi_open) or (-margin <= lo and hi <= margin):
        return "not supported"
    return "cannot tell"
