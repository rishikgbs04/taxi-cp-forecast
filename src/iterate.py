"""E6 Evidence-driven iteration, motivated by E5 (error analysis) and E4 (ablations).

E5 showed that a large part of the remaining walk-forward error sits on
  (a) days whose lag window contains an anomaly (storm collapse, Thanksgiving, Christmas):
      the anomaly is copied forward by the lags and the 7-day reference level, and
  (b) long holiday weekends that the original one-day pre/post-holiday flags miss
      (Memorial Day Friday/Saturday, the day before Thanksgiving).
Fixes tested, each as a switch on the same model family:
  robust lags  - lags/ref read from an anomaly-cleaned series (features.clean_anomalies)
  holiday v2   - two extra calendar flags: long_weekend, thanksgiving (features.HOLIDAY_V2)
Adopted after this run: holiday v2 (robust lags rejected; it hurts h = 1).
E6b  Training-window length (on the adopted features) for monthly retraining: expanding vs. sliding 365 / 180 days
     (does forgetting pre-policy data help once the regime has changed?).

All variants: monthly retrain walk-forward Jan 2025 - Aug 2026, paired block bootstrap vs. the
current configuration, plus a breakdown by E5 day type to check the fix hits the days it targets.
Outputs: results/tables/e6_*.csv, results/figures/fig7_iteration.png
"""
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import load_daily
from features import HOLIDAY_V2
from models import RidgeModel, LGBMModel
from evaluate import metrics, bootstrap_wape_diff
from experiments import FeatureCache, HORIZONS, TABLES, HP, load_hparams, walkforward_retrain
from error_analysis import day_flags

FIG = TABLES.parent / "figures"
VARIANTS = {  # name -> (robust lags, holiday v2)
    "current": (False, False),
    "+ robust lags": (True, False),
    "+ holiday v2": (False, True),
    "+ robust lags + holiday v2": (True, True),
}
WINDOWS = {"expanding": None, "sliding 365 d": 365, "sliding 180 d": 180}


def zoo(robust=False, hol=False):
    a, nl, ne = HP["ridge_alpha"], HP["lgbm_leaves"], HP["lgbm_trees"]
    extra, suf = (HOLIDAY_V2 if hol else ()), ("_robust" if robust else "")
    return [(RidgeModel(alpha=a, normalize=True, extra=extra), "norm" + suf),
            (LGBMModel(normalize=True, num_leaves=nl, n_estimators=ne, extra=extra), "norm" + suf),
            (LGBMModel(num_leaves=nl, n_estimators=ne, extra=extra), "lags" + suf)]


def compare(base, var, h, flags, **tags):
    rows = []
    for model in base.model.unique():
        a, b = base[base.model == model], var[var.model == model]
        d, lo, hi = bootstrap_wape_diff(a, b)
        mb = metrics(b.y, b.yhat)
        r = {"h": h, "model": model, **tags, "WAPE": mb["WAPE"], "Bias": mb["Bias"],
             "dWAPE_vs_current": d, "lo": lo, "hi": hi}
        # WAPE change by E5 day type (segments summed per day)
        for t in ["anomaly day", "lag window has anomaly", "holiday / long weekend", "ordinary day"]:
            days = flags.index[flags.daytype == t]
            aa, bb = a[a.date.isin(days)], b[b.date.isin(days)]
            r[f"dWAPE[{t}]"] = metrics(bb.y, bb.yhat)["WAPE"] - metrics(aa.y, aa.yhat)["WAPE"]
        rows.append(r)
    return rows


def main():
    t0 = time.time()
    load_hparams()
    wide = load_daily()
    fc = FeatureCache(wide)
    feat_rows, win_rows, best_preds = [], [], []
    for h in HORIZONS:
        flags = day_flags(wide, h)
        preds = {v: walkforward_retrain(fc, h, zoo(*f)) for v, f in VARIANTS.items()}
        for v, p in preds.items():
            feat_rows += compare(preds["current"], p, h, flags, variant=v)
        best = preds["+ holiday v2"].assign(h=h)            # adopted configuration (see report)
        best_preds.append(best)
        for w, days in WINDOWS.items():
            p = walkforward_retrain(fc, h, zoo(False, True), train_days=days)
            win_rows += compare(best, p, h, flags, window=w, features="holiday v2")
        print(f"h={h} done {time.time() - t0:.0f}s", flush=True)

    feat = pd.DataFrame(feat_rows)
    feat.to_csv(TABLES / "e6_feature_fixes.csv", index=False)
    win = pd.DataFrame(win_rows).rename(columns={"dWAPE_vs_current": "dWAPE_vs_expanding"})
    win.to_csv(TABLES / "e6_training_window.csv", index=False)
    pd.concat(best_preds).to_parquet(TABLES / "e6_predictions_adopted.parquet")

    # figure: dWAPE by variant, h, model
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), sharey=True)
    vs = [v for v in VARIANTS if v != "current"]
    cols = {"+ robust lags": "#2a78d6", "+ holiday v2": "#eb6834", "+ robust lags + holiday v2": "#1baf7a"}
    for ax, model in zip(axes, feat.model.unique()):
        g = feat[feat.model == model]
        for j, v in enumerate(vs):
            gv = g[g.variant == v].set_index("h").reindex(HORIZONS)
            x = range(len(HORIZONS))
            ax.errorbar([i + (j - 1) * 0.22 for i in x], gv.dWAPE_vs_current * 100,
                        yerr=[(gv.dWAPE_vs_current - gv.lo) * 100, (gv.hi - gv.dWAPE_vs_current) * 100],
                        fmt="o", color=cols[v], ms=5, lw=1.2, label=v)
        ax.axhline(0, color="#0b0b0b", lw=0.8)
        ax.set_xticks(range(len(HORIZONS))); ax.set_xticklabels([f"h = {h}" for h in HORIZONS])
        ax.set_title(model, loc="left", fontsize=10, fontweight="bold")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("WAPE change vs. current (pp, 95% CI)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Fixes from the error analysis, monthly-retrain walk-forward (negative = better)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig7_iteration.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    for df in (feat, win):
        v = df.copy()
        for c in v.columns:
            if v[c].dtype == float:
                v[c] = (v[c] * 100).round(2)
        print(v.to_string(index=False))


if __name__ == "__main__":
    main()
