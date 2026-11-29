"""Render Gate 4 tables as report-ready figures and a short numeric summary."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from data import RESULTS
from g4_inference import PRIMARY_MODELS


def render(table_dir=None, figure_dir=None):
    tables = Path(table_dir) if table_dir is not None else RESULTS / "tables"
    figures = Path(figure_dir) if figure_dir is not None else RESULTS / "figures"
    destinations = (figures / "g4_primary_and_pseudo.png", figures / "g4_zone_coverage.png",
                    tables / "g4_findings.txt")
    if any(path.exists() for path in destinations):
        raise FileExistsError("Gate 4 report outputs already exist; preserve them before rerendering")
    primary = pd.read_csv(tables / "g4_primary_decisions.csv")
    pseudo = pd.read_csv(tables / "g4_pseudo_cutoffs.csv")
    coverage = pd.read_csv(tables / "g4_zone_coverage.csv")
    contrasts = pd.read_csv(tables / "g4_contrasts.csv")
    metadata = json.loads((tables / "g4_completion_metadata.json").read_text())
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, (model, metric) in zip(axes.flat, ((m, e) for m in PRIMARY_MODELS for e in ("H1_WAPE", "H2_WAPE"))):
        row = primary[(primary.model == model) & (primary.metric == metric) & (primary.block_days == 28)].iloc[0]
        comparisons = [("Main: Holm-compatible", row.estimate, row.adjusted_lo, row.adjusted_hi,
                        bool(row.lo_open), bool(row.hi_open), "#b8472b"),
                       ("Main: nominal 95%", row.estimate, row.lo, row.hi, False, False, "#183c67")]
        selected = pseudo[(pseudo.rule == "inclusive") & (pseudo.h == 1) & (pseudo.model == model) &
                          (pseudo.metric == metric) & (pseudo.block_days == 28)].sort_values("cutoff")
        comparisons += [(f"Pseudo: {r.cutoff}", r.estimate, r.lo, r.hi, False, False, "#686868")
                        for r in selected.itertuples()]
        for y, (label, point, lo, hi, left_open, right_open, color) in enumerate(comparisons):
            ax.plot(np.array([lo, hi]) * 100, [y, y], color=color, linewidth=2)
            ax.scatter(point * 100, y, color=color, s=28, zorder=3)
            for endpoint, opened in ((lo, left_open), (hi, right_open)):
                if opened:
                    ax.scatter(endpoint * 100, y, facecolors="white", edgecolors=color, s=35, zorder=4)
        ax.set_yticks(range(len(comparisons)), [r[0] for r in comparisons])
        ax.invert_yaxis()
        ax.axvline(0, color="black", linewidth=.8)
        for margin in (-2, 2):
            ax.axvline(margin, color="#aaa", linestyle="--", linewidth=.7)
        bias = contrasts[(contrasts.comparison == "main") & (contrasts.rule == "inclusive") &
                         (contrasts.h == 1) & (contrasts.model == model) & (contrasts.window == "all") &
                         (contrasts.metric == metric.replace("WAPE", "Bias")) & (contrasts.block_days == 28)].iloc[0]
        ax.set_title(f"{model}: {metric.replace('_', ' ')}\nBias contrast: {bias.estimate * 100:+.2f} pp")
        ax.set_xlabel("Contrast (percentage points)")
        ax.grid(axis="x", alpha=.15)
    fig.suptitle("Gate 4 primary contrasts and retrospective pre-policy comparisons\n"
                 "Inclusive zones, h=1; 28-day blocks. Hollow endpoints exclude zero; dashed lines = ±2 pp.",
                 fontsize=13)
    fig.savefig(destinations[0], dpi=180)
    plt.close(fig)

    coverage["cell"] = coverage.rule + " / h=" + coverage.h.astype(str) + " / " + coverage.model
    columns = [(b, m) for b in (28, 7) for m in ("pooled_WAPE", "pooled_Bias",
                "inside_minus_outside_WAPE", "inside_minus_outside_Bias")]
    matrix = coverage.pivot(index="cell", columns=["block_days", "metric"], values="coverage").reindex(columns=columns)
    matrix = matrix.reindex([f"{rule} / h={h} / {model}"
                             for rule in ("inclusive", "published", "corrected", "nonflex")
                             for h in (1, 7, 28) for model in PRIMARY_MODELS])
    fig, ax = plt.subplots(figsize=(12, 11), constrained_layout=True)
    plot = ax.imshow(matrix.to_numpy() * 100, aspect="auto", cmap="RdYlGn",
                     norm=TwoSlopeNorm(vmin=75, vcenter=95, vmax=100))
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.set_xticks(range(8), [f"{b}d\n{m.replace('inside_minus_outside_', 'group ').replace('pooled_', 'pooled ')}"
                             for b, m in columns], rotation=35, ha="right")
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, f"{matrix.iloc[i, j] * 100:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(plot, ax=ax, label="Empirical coverage (%)", extend="min")
    ax.set_title("Zone-panel no-shift coverage: nominal 95%\n"
                 f"{metadata['coverage_simulations']} empirical-null trials per cell; "
                 f"{metadata['resamples']:,} bootstrap draws. Monte Carlo bounds are in the CSV.")
    fig.savefig(destinations[1], dpi=180)
    plt.close(fig)

    lines = ["GATE 4 — FROZEN YEARLY TRANSITIONS", "",
             "Nominal primary decisions, inclusive zone panel, h=1, 28-day blocks.",
             "All effects and bounds below are percentage points; open zero endpoints exclude zero.",
             "Coverage is empirical and conditional; decisions are not causal findings.", ""]
    for row in primary[primary.block_days == 28].itertuples():
        left, right = ("(" if row.lo_open else "["), (")" if row.hi_open else "]")
        lines.append(f"{row.model} / {row.metric}: {row.estimate*100:+.3f} pp; "
                     f"nominal 95% [{row.lo*100:+.3f}, {row.hi*100:+.3f}]; "
                     f"Holm-compatible {left}{row.adjusted_lo*100:+.3f}, {row.adjusted_hi*100:+.3f}{right}; "
                     f"two-sided Holm p={row.p_holm:.4f}; {row.decision}.")
        bias = contrasts[(contrasts.comparison == "main") & (contrasts.rule == "inclusive") &
                         (contrasts.h == 1) & (contrasts.model == row.model) & (contrasts.window == "all") &
                         (contrasts.metric == row.metric.replace("WAPE", "Bias")) & (contrasts.block_days == 28)].iloc[0]
        lines.append(f"  Bias contrast: {bias.estimate*100:+.3f} pp "
                     f"(nominal 95% [{bias.lo*100:+.3f}, {bias.hi*100:+.3f}]).")
        metric = "pooled_WAPE" if row.metric == "H1_WAPE" else "inside_minus_outside_WAPE"
        calibration = coverage[(coverage.rule == "inclusive") & (coverage.h == 1) &
                               (coverage.model == row.model) & (coverage.metric == metric) & (coverage.block_days == 28)].iloc[0]
        lines.append(f"  Marginal coverage diagnostic: {calibration.coverage*100:.1f}% "
                     f"(Wilson MC interval {calibration.coverage_MC_lo*100:.1f}–{calibration.coverage_MC_hi*100:.1f}%).")
    lines += ["", "COUNT-RULE COMPARISON (h=1, main annual contrast, nominal 28-day intervals)"]
    rules = contrasts[(contrasts.comparison == "main") & (contrasts.h == 1) & (contrasts.window == "all") &
                      (contrasts.block_days == 28) & contrasts.model.isin(PRIMARY_MODELS) &
                      contrasts.metric.isin(["H1_WAPE", "H2_WAPE"])]
    for row in rules.itertuples():
        bias = contrasts[(contrasts.comparison == "main") & (contrasts.rule == row.rule) &
                         (contrasts.h == 1) & (contrasts.model == row.model) & (contrasts.window == "all") &
                         (contrasts.metric == row.metric.replace("WAPE", "Bias")) & (contrasts.block_days == 28)].iloc[0]
        lines.append(f"{row.rule} / {row.model} / {row.metric}: {row.estimate*100:+.3f} pp "
                     f"[{row.lo*100:+.3f}, {row.hi*100:+.3f}]; bias contrast {bias.estimate*100:+.3f} pp; "
                     f"unadjusted {row.decision_unadjusted}.")
    under = coverage[coverage.coverage_MC_hi < .95]
    over = coverage[coverage.coverage_MC_lo > .95]
    lines += ["", f"Coverage: {len(under)} of {len(coverage)} model/rule/horizon/metric/block cells have MC upper bounds below 95%; "
              f"{len(over)} have MC lower bounds above 95%.",
              "These are descriptive diagnostics across many cells, not multiplicity-adjusted coverage tests.",
              "Calibration conclusion: nominal 95% coverage is not validated by this generator; treat nominal decisions as provisional.",
              "The calibration checks marginal intervals, not simultaneous Holm coverage or yearly transition variability.",
              "Pseudo-cutoffs: " + ", ".join(metadata["pseudo_cutoffs"]) + "; highly overlapping annual windows.",
              "All pseudo comparisons are retrospective because October 2023 tuning overlaps the control targets.",
              "September 2026 remains untouched. Python 3.12 locked environment has not been verified."]
    destinations[2].write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved Gate 4 findings and both figures")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    render()
