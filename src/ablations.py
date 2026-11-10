"""E4 Feature-group ablations.

Leave-one-group-out on the recommended setup (monthly retrain, walk-forward Jan 2025 -
Aug 2026) for the two level-normalized models, h = 1, 7, 28. Each ablated model is compared
with the full model on the same days with a paired moving-block bootstrap (95% CI).
Groups are defined in features.FEATURE_GROUPS / features.in_group.

Outputs: results/tables/e4_ablation.csv, results/figures/fig6_ablation.png
"""
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_daily
from features import FEATURE_GROUPS
from models import RidgeModel, LGBMModel
from evaluate import metrics, bootstrap_wape_diff
from experiments import FeatureCache, HORIZONS, TABLES, HP, load_hparams, walkforward_retrain

FIG = TABLES.parent / "figures"
LABEL = {"recent_lags": "Recent lags (last observed week)", "weekly_lags": "Same-weekday lags (4 wk)",
         "roll28": "28-day rolling mean", "holidays": "Holiday flags", "seasonality": "Seasonality (doy, month)",
         "weekday": "Weekday", "segment": "Segment id + weekday×segment"}


def zoo(drop=()):
    a, nl, ne = HP["ridge_alpha"], HP["lgbm_leaves"], HP["lgbm_trees"]
    return [(RidgeModel(alpha=a, normalize=True, drop=drop), "norm"),
            (LGBMModel(normalize=True, num_leaves=nl, n_estimators=ne, drop=drop), "norm")]


def main(horizons=HORIZONS):
    t0 = time.time()
    load_hparams()
    fc = FeatureCache(load_daily())
    rows = []
    for h in horizons:
        full = walkforward_retrain(fc, h, zoo())
        for grp in FEATURE_GROUPS:
            abl = walkforward_retrain(fc, h, zoo(drop=(grp,)))
            for model in full.model.unique():
                a, b = full[full.model == model], abl[abl.model == model]
                d, lo, hi = bootstrap_wape_diff(a, b)
                rows.append({"h": h, "model": model, "dropped": grp, "WAPE_full": metrics(a.y, a.yhat)["WAPE"],
                             "WAPE_ablated": metrics(b.y, b.yhat)["WAPE"], "dWAPE": d, "lo": lo, "hi": hi,
                             "Bias_ablated": metrics(b.y, b.yhat)["Bias"]})
        print(f"h={h} done {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "e4_ablation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    cols = {1: "#2a78d6", 7: "#eb6834", 28: "#1baf7a"}
    for ax, model in zip(axes, res.model.unique()):
        g = res[res.model == model]
        for j, h in enumerate(horizons):
            gh = g[g.h == h].set_index("dropped").reindex(FEATURE_GROUPS)
            y = np.arange(len(FEATURE_GROUPS)) + (j - 1) * 0.25
            ax.errorbar(gh.dWAPE * 100, y, xerr=[(gh.dWAPE - gh.lo) * 100, (gh.hi - gh.dWAPE) * 100], fmt="o",
                        color=cols[h], ms=4, lw=1, capsize=0, label=f"h = {h}")
        ax.axvline(0, color="#0b0b0b", lw=0.8)
        ax.set_title(model, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("WAPE change when the group is removed (pp, 95% CI)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(range(len(FEATURE_GROUPS)))
    axes[0].set_yticklabels([LABEL[g] for g in FEATURE_GROUPS], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Leave-one-group-out ablation, monthly retrain walk-forward (Jan 2025 – Aug 2026)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig6_ablation.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    v = res.copy()
    for c in ["WAPE_full", "WAPE_ablated", "dWAPE", "lo", "hi", "Bias_ablated"]:
        v[c] = (v[c] * 100).round(2)
    pd.set_option("display.width", 200)
    print(v.to_string(index=False))


if __name__ == "__main__":
    main()
