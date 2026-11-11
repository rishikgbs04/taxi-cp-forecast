"""Factorial ablation of explicit demand lags and level normalization.

Four configurations cross calendar/lagged inputs with raw/normalized targets.
Normalized calendar models still use the observed week's reference to reconstruct
trip forecasts; only raw calendar models remove all forecast-time demand inputs.
All four variants use identical eligible training rows, cutoffs and E0 settings.
No holiday-v2 features or post-policy flags are added in this experiment.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_daily, POLICY_START, RESULTS
from evaluate import metrics, bootstrap_error_ci
from event_time import event_windows, validate_predictions
from experiments import HORIZONS, HP, load_hparams, fit_predict, walkforward_retrain, _clean
from features import build_features
from models import RidgeModel, LGBMModel

TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"
VARIANTS = {
    "calendar_only": (False, False),
    "reference_only": (False, True),
    "lags_only": (True, False),
    "lags_and_reference": (True, True),
}
CONTRASTS = [
    ("enable normalization without explicit lags", "reference_only", "calendar_only"),
    ("enable normalization with explicit lags", "lags_and_reference", "lags_only"),
    ("add explicit lags without reference", "lags_only", "calendar_only"),
    ("add explicit lags with reference", "lags_and_reference", "reference_only"),
]


class MechanismFeatureCache:
    """Keep the full lag model's warm-up rows fixed across all four variants."""
    def __init__(self, wide):
        self.wide, self.cache = wide, {}

    def get(self, h, kind):
        if kind not in VARIANTS:
            raise ValueError(f"Unknown normalization ablation: {kind}")
        if (h, kind) not in self.cache:
            frames = {name: build_features(self.wide, h, use_lags=lags, normalize=norm)
                      for name, (lags, norm) in VARIANTS.items()}
            eligible = _clean(frames["lags_and_reference"])[["date", "segment"]]
            for name, frame in frames.items():
                self.cache[h, name] = frame.merge(eligible, on=["date", "segment"],
                                                  how="inner", validate="one_to_one")
        return self.cache[h, kind]


def zoo(variant):
    normalize = VARIANTS[variant][1]
    return [(RidgeModel(alpha=HP["ridge_alpha"], normalize=normalize, label="Ridge"), variant),
            (LGBMModel(normalize=normalize, label="LightGBM", num_leaves=HP["lgbm_leaves"],
                       n_estimators=HP["lgbm_trees"]), variant)]


def summarize_ablation(predictions, n_boot=2000):
    if set(predictions.variant.unique()) != set(VARIANTS):
        raise ValueError("Normalization ablation requires all four configurations")
    for _, group in predictions.groupby("variant"):
        validate_predictions(group)
    rows, contrasts = [], []
    for window, start, end, kind in event_windows(predictions.date.max()):
        period = predictions[predictions.date.between(start, end)]
        groups = {key: group for key, group in period.groupby(["strategy", "model", "h", "variant"])}
        for (strategy, model, h, variant), group in groups.items():
            lags, reference = VARIANTS[variant]
            rows.append({"strategy": strategy, "model": model, "h": h, "variant": variant,
                         "explicit_lags": lags, "origin_reference": reference, "normalized_target": reference,
                         "window": window, "window_type": kind, "start": start, "end": end,
                         "days": group.date.nunique(), **metrics(group.y, group.yhat),
                         **bootstrap_error_ci(group, n_boot=n_boot)})
        for strategy, model, h in period[["strategy", "model", "h"]].drop_duplicates().itertuples(index=False, name=None):
            for name, candidate, reference in CONTRASTS:
                a, b = groups[strategy, model, h, candidate], groups[strategy, model, h, reference]
                ma, mb = metrics(a.y, a.yhat), metrics(b.y, b.yhat)
                ci = bootstrap_error_ci(a, b, n_boot=n_boot)
                contrasts.append({"strategy": strategy, "model": model, "h": h, "contrast": name,
                                  "candidate": candidate, "reference": reference,
                                  "window": window, "window_type": kind, "start": start, "end": end,
                                  "days": a.date.nunique(), "WAPE_candidate": ma["WAPE"],
                                  "WAPE_reference": mb["WAPE"], "dWAPE": ma["WAPE"] - mb["WAPE"],
                                  "dBias": ma["Bias"] - mb["Bias"],
                                  **{("d" + k if k.startswith(("WAPE_", "Bias_")) else k): v
                                     for k, v in ci.items()}})
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def plot_ablation(summary):
    names = {"calendar_only": "Calendar only", "reference_only": "Calendar + reference",
             "lags_only": "Calendar + lags", "lags_and_reference": "Calendar + lags + reference"}
    colors = ["#8c8b86", "#b54c75", "#2a78d6", "#1b9e77"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for row, strategy in enumerate(["frozen", "monthly retrain"]):
        for column, model in enumerate(["Ridge", "LightGBM"]):
            ax = axes[row, column]
            for (variant, label), color in zip(names.items(), colors):
                group = summary[(summary.strategy == strategy) & (summary.model == model) &
                                (summary.variant == variant) & (summary.window == "full follow-up")].sort_values("h")
                x = np.arange(len(group))
                ax.plot(x, group.WAPE * 100, marker="o", color=color, label=label)
                ax.vlines(x, group.WAPE_lo * 100, group.WAPE_hi * 100, color=color, alpha=0.6)
            ax.set_title(f"{model} · {strategy}", loc="left", fontsize=11, fontweight="bold")
            ax.set_xticks(range(len(HORIZONS)), [str(h) for h in HORIZONS])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Full-follow-up WAPE (%)")
    for ax in axes[1]:
        ax.set_xlabel("Forecast horizon (days)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.025))
    fig.suptitle("Separating explicit lag features from the normalization reference", x=0.07, ha="left", fontweight="bold")
    fig.text(0.07, 0.01, "Identical training rows and fixed hyperparameters. Intervals: 95% seven-day block bootstrap.", fontsize=9)
    fig.tight_layout(rect=(0.02, 0.13, 1, 0.96))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig9_normalization_ablation.png", dpi=180)
    plt.close(fig)


def main():
    load_hparams()
    cache = MechanismFeatureCache(load_daily())
    predictions = []
    for h in HORIZONS:
        for variant in VARIANTS:
            frozen = fit_predict(cache, h, (None, POLICY_START - pd.Timedelta(days=h)),
                                 {"wf": (POLICY_START, cache.wide.index.max())}, zoo(variant))
            monthly = walkforward_retrain(cache, h, zoo(variant))
            predictions.extend([frozen.assign(strategy="frozen", variant=variant),
                                monthly.assign(strategy="monthly retrain", variant=variant)])
        print(f"h={h} fits complete", flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    summary, contrasts = summarize_ablation(predictions)
    predictions.to_parquet(TABLES / "e4_normalization_predictions.parquet", index=False)
    summary.to_csv(TABLES / "e4_normalization_metrics.csv", index=False)
    contrasts.to_csv(TABLES / "e4_normalization_contrasts.csv", index=False)
    plot_ablation(summary)
    view = summary[summary.window == "full follow-up"].copy()
    view[["WAPE", "Bias"]] *= 100
    print(view[["strategy", "model", "h", "variant", "WAPE", "Bias"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
