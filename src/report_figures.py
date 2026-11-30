"""Figures for the final report, drawn only from committed tables.

    python src/report_figures.py

Writes results/figures/report_*.png:
  report_flex_recording   monthly Flex Fare share of rows and share of Flex Fare rows with a negative fare
  report_by_rule          H1 and H2 (LightGBM, 1 day ahead) by count rule, next to years without a toll
  report_spec_curve       H1 and H2 for all 84 rule x horizon x model settings, sorted, with 95% intervals
  report_level_pattern    level and pattern parts of the H1 change, by zone group (Gate 5)
  report_recovery         4-week rolling WAPE of adaptation strategies, 2025 vs 2024, with and without Flex Fare

Sized for a 5.5 inch text column (NeurIPS style).
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data import POLICY_START, RESULTS  # noqa: E402

TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"
RULES = ["published", "corrected", "inclusive", "nonflex"]
COLORS = {"published": "#4C72B0", "corrected": "#55A868", "inclusive": "#C44E52", "nonflex": "#8172B2"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def flex_recording():
    a = pd.read_csv(TABLES / "data_filter_audit.csv")
    total = a.groupby("month").n.sum()
    flex = a[a.payment_type == 0].set_index("month")
    sep = pd.read_csv(TABLES / "g8_september_data_check.csv").set_index("month")
    months = pd.PeriodIndex(total.index, freq="M").to_timestamp()
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.plot(months, 100 * flex.n / total, label="Flex Fare share of all rows", color="#C44E52")
    ax.plot(months, 100 * flex.fare_neg / flex.n, label="Flex Fare rows with a negative fare", color="#4C72B0")
    sept = pd.Timestamp("2026-09-01")
    ax.scatter([sept], [100 * sep.flex_share["2026-09"]], color="#C44E52", marker="*", s=80, zorder=3)
    ax.scatter([sept], [100 * sep.negative_share_of_flex["2026-09"]], color="#4C72B0", marker="*", s=80, zorder=3,
               label="September 2026 (holdout)")
    ax.axvline(POLICY_START, color="grey", ls="--", lw=1)
    ax.text(POLICY_START, ax.get_ylim()[1] * 0.95, " toll starts", color="grey", va="top")
    ax.set(ylabel="% of rows")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "report_flex_recording.png", dpi=180)


def by_rule():
    t = pd.read_csv(TABLES / "g4_interpretation.csv")
    t = t[t.model == "LightGBM"].set_index(["metric", "rule"])
    cols = ["2024 to 2025 (H)", "2023 to 2024", "pseudo 2023-12-24", "pseudo 2023-12-31"]
    labels = ["2024 to 2025 (toll)", "2023 to 2024", "pseudo-cutoff Dec 24", "pseudo-cutoff Dec 31"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    x = np.arange(len(RULES))
    for ax, metric, title in zip(axes, ("H1_WAPE", "H2_WAPE"), ("H1: change in WAPE", "H2: inside minus outside")):
        for i, (c, lab) in enumerate(zip(cols, labels)):
            ax.bar(x + (i - 1.5) * 0.2, [100 * t.loc[(metric, r), c] for r in RULES], 0.2, label=lab,
                   color=["#C44E52", "#999999", "#BBBBBB", "#DDDDDD"][i])
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x, RULES)
        ax.set_title(title)
    axes[0].set_ylabel("percentage points")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "report_by_rule.png", dpi=180)


def spec_curve():
    c = pd.read_csv(TABLES / "g4_contrasts.csv")
    c = c[(c.comparison == "main") & (c.window == "all") & (c.block_days == 28)]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), sharey=True)
    for ax, metric, title in zip(axes, ("H1_WAPE", "H2_WAPE"), ("H1", "H2")):
        q = c[c.metric == metric].sort_values("estimate").reset_index(drop=True)
        for rule in RULES:
            r = q[q.rule == rule]
            ax.errorbar(r.index, 100 * r.estimate, yerr=[100 * (r.estimate - r.lo), 100 * (r.hi - r.estimate)],
                        fmt="o", ms=3, lw=0.7, color=COLORS[rule], label=rule)
        ax.axhline(0, color="black", lw=0.6)
        ax.set(title=f"{title}: 84 settings (4 rules x 3 horizons x 7 models)", xlabel="settings, sorted")
        ax.title.set_fontsize(8)
    axes[0].set_ylabel("2024 to 2025, pp (plain 95% interval)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "report_spec_curve.png", dpi=180)


def recovery():
    from g6_adaptation import week_index, weekly_wape
    shown = ["frozen", "weekly full retrain", "sliding 12w", "drift-triggered", "fine-tuned"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    for ax, rule in zip(axes, ("inclusive", "nonflex")):
        d = pd.read_csv(TABLES / f"g6_adaptation_daily_{rule}_h1.csv", parse_dates=["date"])
        d = d[d.group == "all"].copy()
        d["week"] = week_index(d.date, "control")
        treat = d.period == "treatment"
        d.loc[treat, "week"] = week_index(d.date[treat], "treatment")
        for i, strategy in enumerate(shown):
            for period, style in (("treatment", "-"), ("control", ":")):
                c = weekly_wape(d[(d.strategy == strategy) & (d.period == period)])
                ax.plot(c.index, 100 * c.to_numpy(), style, color=f"C{i}", lw=1,
                        label=strategy if period == "treatment" else None)
        ax.set(title=f"{rule} rule", xlabel="weeks since start of period")
    axes[0].set_ylabel("WAPE, 4-week rolling (%)")
    axes[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "report_recovery.png", dpi=200)


def level_pattern():
    d = pd.read_csv(TABLES / "g5_error_changes.csv")
    d = d[(d.model == "LightGBM") & (d.rule == "inclusive") & (d.scale == "unit-month")]
    groups = ["all", "inside", "adjacent", "outside"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    for ax, comp in zip(axes, ("2023 to 2024", "2024 to 2025 (H1)")):
        q = d[d.comparison == comp].set_index("group").loc[groups]
        x = np.arange(len(groups))
        ax.bar(x - 0.2, 100 * q.level, 0.4, label="level (too high / too low)", color="#C44E52")
        ax.bar(x + 0.2, 100 * q.pattern, 0.4, label="pattern (shape across days)", color="#4C72B0")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x, groups)
        ax.set_title(comp)
    axes[0].set_ylabel("change in WAPE, pp")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "report_level_pattern.png", dpi=180)


if __name__ == "__main__":
    for f in (flex_recording, by_rule, spec_curve, level_pattern, recovery):
        f()
    print("report figures written")
