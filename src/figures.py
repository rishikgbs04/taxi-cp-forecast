"""Figures for the checkpoint report (results/figures/*.png)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_daily, POLICY_START, RESULTS, SEGMENTS

FIG, TAB = RESULTS / "figures", RESULTS / "tables"
FIG.mkdir(parents=True, exist_ok=True)
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "ink": "#0b0b0b", "ink2": "#52514e",
     "grid": "#e4e3df", "gray1": "#8c8b86", "gray2": "#b9b8b2", "gray3": "#d3d2cc"}
SEG_C = {"inside": C["blue"], "crossing": C["orange"], "outside": C["aqua"]}
SEG_L = {"inside": "Inside zone", "crossing": "Crossing zone boundary", "outside": "Outside zone"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": C["gray2"],
                     "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": C["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def policy_line(ax, label=True):
    ax.axvline(POLICY_START, color=C["ink"], lw=1, ls="--")
    if label:
        ax.text(POLICY_START + pd.Timedelta(days=6), ax.get_ylim()[1], "Congestion pricing\nstarts Jan 5, 2025",
                va="top", fontsize=8.5, color=C["ink"])


def fig1_series():
    w = load_daily().rolling(7).mean()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for s in SEGMENTS:
        ax.plot(w.index, w[s] / 1000, color=SEG_C[s], lw=2, label=SEG_L[s])
    ax.set_ylabel("Trips per day (thousands, 7-day mean)")
    ax.set_title("Daily yellow-taxi trips by congestion-zone segment, Jan 2024 – Aug 2026")
    policy_line(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8.5)
    fig.savefig(FIG / "fig1_daily_trips.png"); plt.close(fig)


def fig2_walkforward_bias(h=7):
    m = pd.read_csv(TAB / "e2_monthly_metrics.csv")
    m = m[m.h == h]
    models = ["Ridge, calendar only", "LightGBM", "LightGBM (level-normalized)"]
    strat = {"frozen": (C["orange"], "Frozen (trained before Jan 5, 2025)"),
             "monthly retrain": (C["gray1"], "Monthly retrain"),
             "monthly retrain + policy flag": (C["blue"], "Monthly retrain + post-policy flag")}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, mod in zip(axes, models):
        for s, (col, lab) in strat.items():
            g = m[(m.model == mod) & (m.strategy == s)].sort_values("month")
            x = pd.PeriodIndex(g.month, freq="M").to_timestamp()
            ax.plot(x, g.Bias * 100, color=col, lw=2, marker="o", ms=3.5, label=lab)
        ax.axhline(0, color=C["ink"], lw=0.8)
        ax.set_title(mod, fontsize=10)
        ax.tick_params(axis="x", labelrotation=0, labelsize=8)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    axes[0].set_ylabel(f"Monthly forecast bias, % (h={h} days)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Level-dependent models frozen before go-live keep under-forecasting; level-normalized ones do not",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig2_walkforward_bias.png"); plt.close(fig)


def fig3_placebo(h=7, fixed_baseline=False):
    source = "e1_fixed_baseline_degradation.csv" if fixed_baseline else "e1_degradation.csv"
    d = pd.read_csv(TAB / source)
    d = d[d.h == h].copy()
    d["shift"] = (d.Bias_post_xhol - d.Bias_pre_xhol) * 100
    models = list(dict.fromkeys(d.model))
    cuts = {"REAL 2025-01-05": (C["orange"], "o", "Real cutoff: Jan 5, 2025"),
            "placebo 2024-09-01": (C["gray2"], "s", "Placebo: Sep 1, 2024"),
            "placebo 2024-10-01": (C["gray2"], "^", "Placebo: Oct 1, 2024"),
            "placebo 2026-01-05": (C["gray1"], "D", "Post-policy diagnostic: Jan 5, 2026")}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, mod in enumerate(models):
        for j, (cut, (col, mk, lab)) in enumerate(cuts.items()):
            v = d[(d.model == mod) & (d.cutoff == cut)]["shift"].iloc[0]
            ax.scatter(v, i + (j - 1.5) * 0.12, color=col, marker=mk, s=60 if cut.startswith("REAL") else 36,
                       edgecolor="white", linewidth=1, zorder=3, label=lab if i == 0 else None)
    ax.axvline(0, color=C["ink"], lw=0.8)
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models); ax.invert_yaxis()
    ax.set_xlabel("Change in bias, post-window minus pre-window (percentage points, holidays excluded)")
    ax.set_title(f"Bias shift at the real cutoff vs. diagnostic cutoffs (h={h})")
    ax.legend(loc="lower left", bbox_to_anchor=(1.0, 0.0), fontsize=8)
    ax.grid(axis="y", visible=False)
    destination = "fig3_fixed_baseline_bias_shift.png" if fixed_baseline else "fig3_placebo_bias_shift.png"
    fig.savefig(FIG / destination); plt.close(fig)


def fig4_segments(h=7):
    s = pd.read_csv(TAB / "e3_segment_metrics_walkforward.csv")
    s = s[(s.h == h) & (s.strategy == "frozen") & (s.window == "2025 H1 (Jan 5-Jun)")]
    models = ["Weekday mean", "Ridge, calendar only", "Ridge", "LightGBM",
              "Ridge (level-normalized)", "LightGBM (level-normalized)", "Seasonal naive"]
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    wbar = 0.26
    for k, seg in enumerate(SEGMENTS):
        vals = [s[(s.model == m) & (s.segment == seg)].Bias.iloc[0] * 100 for m in models]
        ax.bar(np.arange(len(models)) + (k - 1) * (wbar + 0.02), vals, width=wbar, color=SEG_C[seg],
               label=SEG_L[seg], edgecolor="white", linewidth=1)
    ax.axhline(0, color=C["ink"], lw=0.8)
    ax.set_xticks(range(len(models))); ax.set_xticklabels([m.replace(" (", "\n(").replace(", ", ",\n") for m in models], fontsize=8)
    ax.set_ylabel(f"Bias, % (frozen, h={h})")
    ax.set_title("Under-forecasting by segment, Jan 5 – Jun 30, 2025 (models frozen before go-live)")
    ax.legend(loc="lower right", fontsize=8); ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "fig4_segment_bias.png"); plt.close(fig)


if __name__ == "__main__":
    fig1_series(); fig2_walkforward_bias(); fig3_placebo(); fig4_segments()
    print("figures ->", FIG)
