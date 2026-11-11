"""Event-time evaluation of saved, origin-safe walk-forward forecasts.

Disjoint windows: post-policy days 1-7, 8-28, 29-90, 91-365. First-year and
full-follow-up summaries overlap these windows and must not be added to them.
Metrics pool segment errors without cancellation. Differences are candidate
minus reference; negative dWAPE is better. These are predictive comparisons.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import POLICY_START, RESULTS, SEGMENTS
from evaluate import metrics, bootstrap_error_ci

TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"
WINDOWS = [("days 1-7", 1, 7), ("days 8-28", 8, 28),
           ("days 29-90", 29, 90), ("days 91-365", 91, 365)]


def event_windows(end):
    if end < POLICY_START + pd.Timedelta(days=364):
        raise ValueError("Event-time evaluation requires a complete first post-policy year")
    windows = [(name, POLICY_START + pd.Timedelta(days=first - 1),
                POLICY_START + pd.Timedelta(days=last - 1), "disjoint")
               for name, first, last in WINDOWS]
    return windows + [("first 365 days", POLICY_START, POLICY_START + pd.Timedelta(days=364), "summary"),
                      ("full follow-up", POLICY_START, end, "summary")]


def validate_predictions(pred):
    keys = ["strategy", "model", "h", "date", "segment"]
    if pred.empty or pred.duplicated(keys).any():
        raise ValueError("Predictions must have unique, nonempty forecast keys")
    if not np.isfinite(pred[["y", "yhat"]].to_numpy()).all() or (pred.y <= 0).any():
        raise ValueError("Predictions must be finite with positive actuals")
    if not pred.date.eq(pred.date.dt.normalize()).all() or pred.date.min() != POLICY_START:
        raise ValueError("Daily predictions must begin on the policy date")
    if (pred.h < 1).any() or not (pred.h == pred.h.astype(int)).all():
        raise ValueError("Horizons must be positive whole days")
    if pred.groupby(["date", "segment"]).y.nunique().max() != 1:
        raise ValueError("Actuals must agree across models, strategies and horizons")
    expected = pd.MultiIndex.from_product(
        [pd.date_range(POLICY_START, pred.date.max()), SEGMENTS], names=["date", "segment"])
    for key, group in pred.groupby(["strategy", "model", "h"]):
        observed = pd.MultiIndex.from_frame(group[["date", "segment"]])
        if len(observed) != len(expected) or len(expected.difference(observed)):
            raise ValueError(f"Incomplete or inconsistent date/segment coverage for {key}")


def event_time_tables(pred, n_boot=2000):
    validate_predictions(pred)
    windows = event_windows(pred.date.max())
    rows, comparisons = [], []
    for name, start, end, kind in windows:
        period = pred[pred.date.between(start, end)]
        groups = {key: group for key, group in period.groupby(["strategy", "model", "h"], sort=True)}
        for (strategy, model, h), group in groups.items():
            tags = {"strategy": strategy, "model": model, "h": h, "window": name,
                    "window_type": kind, "start": start, "end": end,
                    "days": group.date.nunique(), "block_days": 7}
            dates = group.date.drop_duplicates()
            rows.append({**tags, **metrics(group.y, group.yhat),
                         "days_with_post_policy_origin": int((dates - pd.Timedelta(days=h) >= POLICY_START).sum()),
                         **bootstrap_error_ci(group, n_boot=n_boot)})
            references = [("vs seasonal naive", ("frozen", "Seasonal naive", h)),
                          ("vs weekday mean", ("frozen", "Weekday mean", h))]
            if strategy != "frozen":
                references.append(("vs frozen same model", ("frozen", model, h)))
            for comparison, reference_key in references:
                if reference_key == (strategy, model, h):
                    continue
                if reference_key not in groups:
                    raise ValueError(f"Missing comparison reference {reference_key}")
                reference = groups[reference_key]
                mg, mr = metrics(group.y, group.yhat), metrics(reference.y, reference.yhat)
                ci = bootstrap_error_ci(group, reference, n_boot=n_boot)
                comparisons.append({**tags, "comparison": comparison,
                                    "reference_strategy": reference_key[0], "reference_model": reference_key[1],
                                    "dWAPE": mg["WAPE"] - mr["WAPE"], "dBias": mg["Bias"] - mr["Bias"],
                                    **{("d" + k if k.startswith(("WAPE_", "Bias_")) else k): v
                                       for k, v in ci.items()}})
    return pd.DataFrame(rows), pd.DataFrame(comparisons)


def plot_event_time(summary):
    models = {"Weekday mean": ("Weekday mean", "#8c8b86"),
              "Seasonal naive": ("Seasonal naive", "#b77c24"),
              "Ridge, calendar only": ("Calendar Ridge", "#b54c75"),
              "LightGBM": ("LightGBM", "#2a78d6"),
              "LightGBM (level-normalized)": ("Normalized LightGBM", "#1b9e77")}
    horizons = sorted(summary.h.unique())
    fig, axes = plt.subplots(2, len(horizons), figsize=(13, 7), squeeze=False, sharey="row")
    window_order = [name for name, _, _ in WINDOWS]
    for column, h in enumerate(horizons):
        for model, (label, color) in models.items():
            group = (summary[(summary.strategy == "frozen") & (summary.model == model) & (summary.h == h)]
                     .set_index("window").reindex(window_order))
            for row, metric in enumerate(["WAPE", "Bias"]):
                ax = axes[row, column]
                ax.plot(range(4), group[metric] * 100, color=color, marker="o", ms=4, lw=1.5, label=label)
                ax.vlines(range(4), group[f"{metric}_lo"] * 100, group[f"{metric}_hi"] * 100,
                          color=color, lw=1, alpha=0.7)
        axes[0, column].set_title(f"h = {h} {'day' if h == 1 else 'days'}", loc="left", fontweight="bold")
        axes[1, column].axhline(0, color="#333333", lw=0.8)
        for row in range(2):
            ax = axes[row, column]
            ax.set_xticks(range(4), ["1–7", "8–28", "29–90", "91–365"])
            ax.set_xlabel("Post-policy days (disjoint windows)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("WAPE (%)")
    axes[1, 0].set_ylabel("Signed bias (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.045))
    fig.suptitle("Frozen forecast errors by time since congestion pricing began", x=0.06, ha="left", fontweight="bold")
    fig.text(0.06, 0.015, "Errors pooled across three segments. 95% seven-day block-bootstrap intervals shown only for windows ≥28 days.",
             fontsize=9, color="#444444")
    fig.tight_layout(rect=(0.02, 0.11, 1, 0.96))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig8_event_time.png", dpi=180)
    plt.close(fig)


def main():
    predictions = pd.read_parquet(TABLES / "e2_predictions.parquet")
    summary, comparisons = event_time_tables(predictions)
    summary.to_csv(TABLES / "e2_event_time_metrics.csv", index=False)
    comparisons.to_csv(TABLES / "e2_event_time_comparisons.csv", index=False)
    plot_event_time(summary)
    view = summary[(summary.strategy == "frozen") &
                   summary.model.isin(["Weekday mean", "Seasonal naive", "LightGBM (level-normalized)"])].copy()
    view[["WAPE", "Bias"]] *= 100
    print(view[["model", "h", "window", "WAPE", "Bias", "ci_status"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
