"""Diagnose normalization-reference errors and test observed anomaly flags.

Candidate features describe demand available at t-h, preserving every raw lag,
target and reference. Both variants retain the adopted holiday-v2 features and
fixed E0 settings. Target-day anomaly labels are used only for error analysis.
Chronological slices are stability diagnostics of previously inspected data,
not an untouched confirmation set. No variant is automatically adopted.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_daily, POLICY_START, RESULTS, SEGMENTS
from evaluate import metrics, bootstrap_error_ci
from event_time import validate_predictions
from experiments import FeatureCache, HORIZONS, HP, load_hparams, fit_predict, walkforward_retrain
from features import HOLIDAY_V2, ANOMALY_FEATURES, clean_anomalies
from models import RidgeModel, LGBMModel

TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"
CONDITIONS = ["target anomaly", "reference includes anomaly", "older lag anomaly", "ordinary"]


def diagnostics(wide, cache, h):
    frame = cache.get(h, "norm_flags")[["date", "segment", "ref", *ANOMALY_FEATURES]].copy()
    target = pd.concat([
        pd.DataFrame({"date": wide.index, "segment": segment,
                      "target_anomaly": clean_anomalies(np.log(wide[segment]))[1].to_numpy()})
        for segment in SEGMENTS
    ], ignore_index=True)
    frame = frame.merge(target, on=["date", "segment"], validate="one_to_one")
    frame["condition"] = np.select(
        [frame.target_anomaly, frame.reference_anomaly_fraction > 0, frame.lag28_anomaly_fraction > 0],
        CONDITIONS[:3], default="ordinary")
    frame["origin"] = frame.date - pd.Timedelta(days=h)
    frame["h"] = h
    return frame[frame.date >= POLICY_START].reset_index(drop=True)


def zoo(flags=False):
    extra = [*HOLIDAY_V2, *(ANOMALY_FEATURES if flags else [])]
    kind = "norm_flags" if flags else "norm"
    return [(RidgeModel(alpha=HP["ridge_alpha"], normalize=True, extra=extra), kind),
            (LGBMModel(normalize=True, num_leaves=HP["lgbm_leaves"],
                       n_estimators=HP["lgbm_trees"], extra=extra), kind)]


def summarize_iteration(predictions, diagnostic, n_boot=2000):
    if set(predictions.variant.unique()) != {"holiday_v2", "holiday_v2_and_flags"}:
        raise ValueError("Both baseline and anomaly-flag predictions are required")
    for _, group in predictions.groupby("variant"):
        validate_predictions(group)
    end = predictions.date.max()
    year_end = POLICY_START + pd.Timedelta(days=364)
    if end <= year_end:
        raise ValueError("Chronological comparison requires follow-up beyond the first year")
    windows = [("first 28 days", POLICY_START, POLICY_START + pd.Timedelta(days=27)),
               ("first 365 days", POLICY_START, year_end),
               ("later follow-up", year_end + pd.Timedelta(days=1), end),
               ("full follow-up", POLICY_START, end)]
    summary, comparisons, decomposition = [], [], []
    joined = predictions.merge(diagnostic, on=["date", "segment", "h"], how="left", validate="many_to_one")
    if joined.condition.isna().any():
        raise ValueError("Every forecast requires reference diagnostics")
    for window, start, finish in windows:
        period = joined[joined.date.between(start, finish)]
        for (strategy, model, h), group in period.groupby(["strategy", "model", "h"]):
            base = group[group.variant == "holiday_v2"]
            candidate = group[group.variant == "holiday_v2_and_flags"]
            tags = {"strategy": strategy, "model": model, "h": h, "window": window,
                    "start": start, "end": finish, "days": base.date.nunique()}
            a, b = metrics(base.y, base.yhat), metrics(candidate.y, candidate.yhat)
            ci = bootstrap_error_ci(candidate, base, n_boot=n_boot)
            comparisons.append({**tags, "WAPE_baseline": a["WAPE"], "WAPE_flags": b["WAPE"],
                                "dWAPE": b["WAPE"] - a["WAPE"], "dBias": b["Bias"] - a["Bias"],
                                **{("d" + k if k.startswith(("WAPE_", "Bias_")) else k): v
                                   for k, v in ci.items()}})
            for variant, forecasts in group.groupby("variant"):
                summary.append({**tags, "variant": variant, **metrics(forecasts.y, forecasts.yhat),
                                **bootstrap_error_ci(forecasts, n_boot=n_boot)})
                total_error = (forecasts.yhat - forecasts.y).abs().sum()
                for condition, part in forecasts.groupby("condition"):
                    decomposition.append({**tags, "variant": variant, "condition": condition,
                                          "condition_days": part.date.nunique(),
                                          "observation_share": len(part) / len(forecasts),
                                          "absolute_error_share": (part.yhat - part.y).abs().sum() / total_error,
                                          "mean_reference_log_deviation": part.reference_log_deviation.mean(),
                                          **metrics(part.y, part.yhat)})
    return pd.DataFrame(summary), pd.DataFrame(comparisons), pd.DataFrame(decomposition)


def plot_iteration(comparisons):
    windows = ["first 365 days", "later follow-up", "full follow-up"]
    colors = ["#2a78d6", "#eb6834", "#1b9e77"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for row, strategy in enumerate(["frozen", "monthly retrain"]):
        for column, model in enumerate(comparisons.model.unique()):
            ax = axes[row, column]
            for j, (window, color) in enumerate(zip(windows, colors)):
                group = comparisons[(comparisons.strategy == strategy) & (comparisons.model == model) &
                                    (comparisons.window == window)].sort_values("h")
                x = np.arange(len(group)) + (j - 1) * 0.15
                ax.scatter(x, group.dWAPE * 100, color=color, s=25, label=window)
                ax.vlines(x, group.dWAPE_lo * 100, group.dWAPE_hi * 100, color=color, lw=1.5)
            ax.axhline(0, color="#333333", lw=0.8)
            ax.set_title(f"{model.replace(' (level-normalized)', '')} · {strategy}", loc="left", fontsize=11, fontweight="bold")
            ax.set_xticks(range(len(HORIZONS)), [str(h) for h in HORIZONS])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("WAPE change (pp)")
    for ax in axes[1]:
        ax.set_xlabel("Forecast horizon (days)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.05))
    fig.suptitle("Effect of observed anomaly indicators on forecast accuracy", x=0.07, ha="left", fontweight="bold")
    fig.text(0.07, 0.015, "Negative is better. Paired 95% seven-day block-bootstrap intervals. Chronological slices are exploratory.", fontsize=9)
    fig.tight_layout(rect=(0.02, 0.13, 1, 0.96))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig10_anomaly_flags.png", dpi=180)
    plt.close(fig)


def main():
    load_hparams()
    wide = load_daily()
    cache = FeatureCache(wide)
    predictions, diagnostic = [], []
    for h in HORIZONS:
        diagnostic.append(diagnostics(wide, cache, h))
        for flags in (False, True):
            variant = "holiday_v2_and_flags" if flags else "holiday_v2"
            frozen = fit_predict(cache, h, (None, POLICY_START - pd.Timedelta(days=h)),
                                 {"wf": (POLICY_START, wide.index.max())}, zoo(flags))
            monthly = walkforward_retrain(cache, h, zoo(flags))
            predictions.extend([frozen.assign(strategy="frozen", variant=variant),
                                monthly.assign(strategy="monthly retrain", variant=variant)])
        print(f"h={h} fits complete", flush=True)
    predictions, diagnostic = pd.concat(predictions, ignore_index=True), pd.concat(diagnostic, ignore_index=True)
    summary, comparisons, decomposition = summarize_iteration(predictions, diagnostic)
    predictions.to_parquet(TABLES / "e6_anomaly_flag_predictions.parquet", index=False)
    diagnostic.to_parquet(TABLES / "e5_reference_diagnostics.parquet", index=False)
    summary.to_csv(TABLES / "e6_anomaly_flag_metrics.csv", index=False)
    comparisons.to_csv(TABLES / "e6_anomaly_flag_comparisons.csv", index=False)
    decomposition.to_csv(TABLES / "e5_reference_error_conditions.csv", index=False)
    plot_iteration(comparisons)
    view = comparisons[comparisons.window == "full follow-up"].copy()
    view[["WAPE_baseline", "WAPE_flags", "dWAPE", "dWAPE_lo", "dWAPE_hi"]] *= 100
    print(view[["strategy", "model", "h", "WAPE_baseline", "WAPE_flags", "dWAPE", "dWAPE_lo", "dWAPE_hi"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
