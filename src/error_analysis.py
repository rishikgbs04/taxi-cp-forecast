"""E5 Failure / error analysis of the walk-forward forecasts (Jan 2025 - Aug 2026).

Reads results/tables/e2_predictions.parquet (no refitting) and asks *where* the
remaining error of the best configuration (monthly retrain, LightGBM level-normalized)
comes from:

  * worst days            - top-25 days by absolute error (all segments summed)
  * day types             - share of total error from holidays / long weekends,
                            anomaly days (|log y - same-weekday 4-week median| > 0.35),
                            days whose lag window contains an anomaly ("contaminated"),
                            and ordinary days
  * weekday               - WAPE and bias per weekday
  * residual autocorrelation of daily % error (does error persist?)

Metrics here are on city-wide daily totals (segments summed), so WAPE is a little lower
than the per-segment WAPE in e2_overall.csv.

Outputs: results/tables/e5_*.csv, results/figures/fig5_error_timeline.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_daily, RESULTS, SEGMENTS
from features import calendar_features, clean_anomalies, lag_spec
from evaluate import metrics

TAB, FIG = RESULTS / "tables", RESULTS / "figures"
BEST = ("monthly retrain", "LightGBM (level-normalized)")
COMPARE = [("frozen", "Seasonal naive"), ("frozen", "LightGBM"), ("monthly retrain", "LightGBM"), BEST]


def day_flags(wide: pd.DataFrame, h: int) -> pd.DataFrame:
    """Per-date flags. An anomaly day is one where *total* trips deviate > threshold from the
    same-weekday median; a day is lag-contaminated if any day its features read is an anomaly."""
    tot = np.log(wide.sum(axis=1))
    _, anom = clean_anomalies(tot)
    recent, weekly = lag_spec(h)
    reads = sorted(set(recent + weekly) | set(range(h, h + 28)))       # lags + roll28 window
    contam = pd.concat([anom.shift(k, fill_value=False) for k in reads], axis=1).any(axis=1)
    cal = calendar_features(wide.index)
    f = pd.DataFrame(index=wide.index)
    f["anomaly"] = anom
    f["contaminated"] = contam & ~anom
    f["holiday_like"] = (cal[["holiday", "pre_holiday", "post_holiday", "xmas_window", "long_weekend",
                             "thanksgiving"]].sum(axis=1) > 0)
    f["daytype"] = np.select([f.anomaly, f.holiday_like, f.contaminated],
                             ["anomaly day", "holiday / long weekend", "lag window has anomaly"], "ordinary day")
    f["dev_vs_norm_pct"] = (np.exp(tot - pd.concat([tot.shift(7 * k) for k in range(1, 5)], axis=1)
                                   .median(axis=1)) - 1) * 100
    return f


def daily(pred):
    d = pred.groupby("date").agg(y=("y", "sum"), yhat=("yhat", "sum"))
    d["abs_err"] = (d.yhat - d.y).abs()
    d["pct_err"] = (d.yhat - d.y) / d.y * 100
    return d


def main():
    wide = load_daily()
    p = pd.read_parquet(TAB / "e2_predictions.parquet")

    # --- worst days for the best configuration, h = 1
    best1 = p[(p.strategy == BEST[0]) & (p.model == BEST[1]) & (p.h == 1)]
    f1 = day_flags(wide, 1)
    d = daily(best1).join(f1)
    d["share_of_total_abs_err_pct"] = d.abs_err / d.abs_err.sum() * 100
    worst = d.sort_values("abs_err", ascending=False).head(25).copy()
    worst.insert(0, "weekday", worst.index.day_name())
    worst.round(2).to_csv(TAB / "e5_worst_days.csv")
    top5 = d.abs_err.sort_values(ascending=False)
    conc = top5.head(int(len(d) * 0.05)).sum() / top5.sum()

    # --- error decomposition by day type, all horizons, a few strategies/models
    rows = []
    for h in sorted(p.h.unique()):
        fl = day_flags(wide, h)
        for s, m in COMPARE:
            g = p[(p.strategy == s) & (p.model == m) & (p.h == h)]
            dd = daily(g).join(fl)
            tot_ae = dd.abs_err.sum()
            for t, gg in dd.groupby("daytype"):
                mt = metrics(gg.y, gg.yhat)
                rows.append({"h": h, "strategy": s, "model": m, "daytype": t, "days": len(gg),
                             "share_of_days_pct": len(gg) / len(dd) * 100,
                             "share_of_abs_err_pct": gg.abs_err.sum() / tot_ae * 100,
                             "WAPE": mt["WAPE"], "Bias": mt["Bias"]})
            rows.append({"h": h, "strategy": s, "model": m, "daytype": "ALL", "days": len(dd),
                         "share_of_days_pct": 100, "share_of_abs_err_pct": 100,
                         **{k: metrics(dd.y, dd.yhat)[k] for k in ("WAPE", "Bias")}})
    dt = pd.DataFrame(rows)
    dt.to_csv(TAB / "e5_error_by_daytype.csv", index=False)

    # --- weekday profile and residual autocorrelation for the best configuration
    wk = []
    for h in sorted(p.h.unique()):
        g = p[(p.strategy == BEST[0]) & (p.model == BEST[1]) & (p.h == h)]
        dd = daily(g)
        for wd, gg in dd.groupby(dd.index.day_of_week):
            mt = metrics(gg.y, gg.yhat)
            wk.append({"h": h, "weekday": gg.index[0].day_name(),
                       "WAPE": mt["WAPE"], "Bias": mt["Bias"]})
        e = dd.pct_err - dd.pct_err.mean()
        for lag in (1, 7):
            wk.append({"h": h, "weekday": f"ACF lag {lag}", "WAPE": np.nan,
                       "Bias": float((e * e.shift(lag)).mean() / e.var())})
    pd.DataFrame(wk).to_csv(TAB / "e5_weekday_and_acf.csv", index=False)

    # --- figure: daily % error timeline, h = 1, anomaly days marked
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(d.index, d.pct_err.clip(-60, 60), color="#2a78d6", lw=0.9)
    an = d[d.anomaly]
    ax.scatter(an.index, an.pct_err.clip(-60, 60), color="#eb6834", s=22, zorder=3,
               label="Anomaly day (trips > 30% off same-weekday norm)")
    ct = d[d.contaminated]
    ax.scatter(ct.index, ct.pct_err.clip(-60, 60), color="#8c8b86", s=8, zorder=2,
               label="Lag window contains an anomaly day")
    ax.axhline(0, color="#0b0b0b", lw=0.8)
    ax.set_ylabel("Daily forecast error, % (clipped ±60)")
    ax.set_title("Walk-forward error, monthly retrain LightGBM (level-normalized), h = 1", loc="left",
                 fontweight="bold", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(FIG / "fig5_error_timeline.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    pd.set_option("display.width", 200)
    print(f"top 5% of days carry {conc:.1%} of absolute error (h=1, best config)")
    print(worst[["weekday", "y", "yhat", "pct_err", "daytype", "dev_vs_norm_pct"]].head(12).round(1).to_string())
    v = dt[(dt.strategy == BEST[0]) & (dt.model == BEST[1])].copy()
    for c in ["share_of_days_pct", "share_of_abs_err_pct"]:
        v[c] = v[c].round(1)
    for c in ["WAPE", "Bias"]:
        v[c] = (v[c] * 100).round(1)
    print(v.drop(columns=["strategy", "model"]).to_string(index=False))


if __name__ == "__main__":
    main()
