"""Gate 4, step 1: empirical no-shift simulation of block-bootstrap coverage.

Only pre-policy fixed-baseline forecasts calibrate the synthetic population.
Both arms are drawn independently from that same population, making every
population contrast exactly zero. These are not real transition estimates.
"""
import argparse
import hashlib
import json
import platform

import numpy as np
import pandas as pd

from data import POLICY_START, RESULTS
from evaluate import _block_idx

SOURCE = RESULTS / "tables" / "e1_fixed_baseline_predictions.parquet"
METRICS = ("pooled_WAPE", "pooled_Bias", "inside_minus_outside_WAPE", "inside_minus_outside_Bias")
GROUPS = ("all", "inside", "outside")


def daily_components(predictions):
    """Daily denominator, absolute error and signed error for each group.

    Reject incomplete or post-policy calibration inputs. Crossing contributes
    to the pooled metric; it is not reinterpreted as the new adjacent group.
    """
    frame = predictions.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.empty or frame.date.isna().any() or (frame.date >= POLICY_START).any():
        raise ValueError("Calibration requires nonempty, exclusively pre-policy dates")
    if frame.duplicated(["date", "segment"]).any():
        raise ValueError("Calibration keys must be unique")
    units = set(frame.segment)
    if units != {"inside", "crossing", "outside"}:
        raise ValueError("Calibration requires the three legacy segments")
    dates = pd.DatetimeIndex(sorted(frame.date.unique())).as_unit("ns")
    if not dates.equals(pd.date_range(dates.min(), dates.max())):
        raise ValueError("Calibration dates must be consecutive")
    if not frame.groupby("date").size().eq(3).all():
        raise ValueError("Every calibration date requires all three segments")
    values = frame[["y", "yhat"]].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any() or (frame.y <= 0).any():
        raise ValueError("Calibration requires finite nonnegative forecasts and positive actuals")
    frame["error"] = frame.yhat - frame.y
    frame["ae"] = frame.error.abs()
    return np.concatenate([
        (frame if group == "all" else frame[frame.segment == group])
        .groupby("date")[["y", "ae", "error"]].sum().reindex(dates).to_numpy()
        for group in GROUPS
    ], axis=1)


def block_totals(components, block, rng, resamples):
    """Same draws as _block_idx, summing contiguous blocks via prefix sums.

    All units and error components share each day draw. The final partial block
    is truncated exactly as in the existing moving-block sampler.
    """
    n = len(components)
    if not 1 <= block <= n or resamples < 1:
        raise ValueError("Require 1 <= block <= days and positive resamples")
    indices = _block_idx(n, block, rng, resamples)
    starts = indices[:, ::block]
    lengths = np.minimum(block, n - np.arange(0, n, block))
    prefix = np.vstack([np.zeros((1, components.shape[1])), np.cumsum(components, axis=0)])
    return (prefix[starts + lengths] - prefix[starts]).sum(axis=1)


def scores(totals):
    totals = np.asarray(totals)
    ratios = [totals[..., 3 * g + 1:3 * g + 3] / totals[..., 3 * g:3 * g + 1]
              for g in range(3)]
    return np.concatenate([ratios[0], ratios[1] - ratios[2]], axis=-1)


def independent_intervals(control, treatment, block, resamples, rng):
    """Percentile intervals for treatment minus control; arms are independent."""
    a = block_totals(control, block, rng, resamples)
    b = block_totals(treatment, block, rng, resamples)
    return np.quantile(scores(b) - scores(a), [0.025, 0.975], axis=0)


def wilson_interval(successes, trials):
    """95% binomial Monte Carlo interval for the measured coverage fraction."""
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    radius = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return center - radius, center + radius


def simulate(components, simulations=500, resamples=2000, days=364,
             source_block=28, blocks=(28, 7), seed=20261124):
    """Generate two no-shift arms from one empirical population in each trial.

    Source blocks wrap circularly so every source day has the same marginal
    probability at every synthetic position. Inference uses the protocol's
    noncircular moving blocks. Generator and inference RNG streams are separate;
    changing the inference block list cannot change the synthetic arms.
    """
    components = np.asarray(components, dtype=float)
    if (components.ndim != 2 or components.shape[1] != 9 or
            not np.isfinite(components).all() or (components[:, ::3] <= 0).any()):
        raise ValueError("Require finite daily components with positive denominators")
    if simulations < 2 or resamples < 2 or days < 1 or not 1 <= source_block <= len(components):
        raise ValueError("Invalid simulation counts, days or source block")
    if not blocks or len(set(blocks)) != len(blocks) or any(b < 1 or b > days for b in blocks):
        raise ValueError("Inference blocks must be unique and between 1 and days")
    generator_seed, bootstrap_seed = np.random.SeedSequence(seed).spawn(2)
    generator = np.random.default_rng(generator_seed)
    inference_seeds = bootstrap_seed.spawn(simulations)
    rows = []
    for trial in range(simulations):
        # Shared source population, independent draws for the two arms.
        starts = generator.integers(0, len(components), size=(2, int(np.ceil(days / source_block))))
        indices = ((starts[..., None] + np.arange(source_block)) % len(components)).reshape(2, -1)[:, :days]
        control, treatment = components[indices]
        point = scores(treatment.sum(axis=0)) - scores(control.sum(axis=0))
        for block in blocks:
            # A block-specific stream keeps results invariant to block-list order.
            rng = np.random.default_rng(np.random.SeedSequence(
                [*inference_seeds[trial].generate_state(4).tolist(), block]))
            lo, hi = independent_intervals(control, treatment, block, resamples, rng)
            for j, metric in enumerate(METRICS):
                rows.append({"trial": trial, "block_days": block, "metric": metric,
                             "synthetic_estimate": point[j], "lo": lo[j], "hi": hi[j],
                             "null_value": 0.0, "covered": bool(lo[j] <= 0 <= hi[j])})
    runs = pd.DataFrame(rows)
    summary = []
    for (block, metric), group in runs.groupby(["block_days", "metric"], sort=False):
        count = int(group.covered.sum())
        low, high = wilson_interval(count, len(group))
        summary.append({"block_days": block, "metric": metric, "simulations": len(group),
                        "resamples": resamples, "arm_days": days, "source_block_days": source_block,
                        "nominal_coverage": 0.95, "covered_trials": count, "coverage": count / len(group),
                        "coverage_MC_lo": low, "coverage_MC_hi": high,
                        "mean_interval_width": (group.hi - group.lo).mean(),
                        "mean_synthetic_estimate": group.synthetic_estimate.mean(), "seed": seed})
    return pd.DataFrame(summary), runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=500)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()
    predictions = pd.read_parquet(SOURCE)
    calibration = predictions[(predictions.cutoff == "placebo 2024-09-01") &
                              (predictions.model == "LightGBM") & (predictions.h == 1)]
    components = daily_components(calibration)
    summary, runs = simulate(components, args.simulations, args.resamples, seed=args.seed)
    root = RESULTS / "tables"
    root.mkdir(parents=True, exist_ok=True)
    summary.to_csv(root / "g4_bootstrap_coverage.csv", index=False)
    runs.to_csv(root / "g4_bootstrap_coverage_runs.csv", index=False)
    metadata = {"source": str(SOURCE.relative_to(RESULTS.parent)),
                "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                "calibration_start": str(calibration.date.min().date()),
                "calibration_end": str(calibration.date.max().date()),
                "calibration_days": len(components), "source_model": "LightGBM", "source_horizon": 1,
                "source_cutoff": "placebo 2024-09-01",
                "units": "three legacy segments; not the 60-unit zone panel",
                "null": "independent arms from identical circular-block empirical population",
                "source_block_days": 28, "inference_blocks": [28, 7], "arm_days": 364,
                "simulations": args.simulations, "resamples": args.resamples, "seed": args.seed,
                "intervals": "unadjusted two-sided 95% percentile; Monte Carlo bounds use Wilson",
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "pandas": pd.__version__},
                "scope": "simulation only; no real H1/H2 estimates or holdout access"}
    with open(root / "g4_bootstrap_coverage_metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    print(summary[["block_days", "metric", "coverage", "coverage_MC_lo", "coverage_MC_hi"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
