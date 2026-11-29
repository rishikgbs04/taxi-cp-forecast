"""Gate 6, E3: how much do retraining and updating recover forecast accuracy after a change, beyond an ordinary year?

    python src/g6_adaptation.py run RULE H     forecasts for one count rule and horizon (inclusive/nonflex, 1/7)
    python src/g6_adaptation.py summarize      metrics, gains and recovery from all runs

Strategies, all LightGBM with the October 2023 settings (g4_selected_hparams.json), updated each Sunday:
  frozen               trained once on the 364 days before the period, as in Gate 4
  weekly full retrain  all labels so far
  sliding 4/12/26/52w  the last 4, 12, 26 or 52 weeks of labels
  policy-aware         all labels plus the post-policy indicator (from two weeks after go-live)
  drift-triggered      frozen until Page-Hinkley flags its errors (threshold from g6_drift.py), then the last 52 weeks
  fine-tuned           frozen model plus 25 trees a week, fitted to the last 4 weeks of labels

Periods: control 2024-01-07 to 2025-01-04 (an ordinary year), treatment 2025-01-05 to 2026-08-31.
A model refitted on Sunday s uses labels up to s - h only, so every forecast in that week is origin-safe.
H3 excess gain = (frozen WAPE - strategy WAPE) in the first treatment year minus the same in the control year.
Designed on 2026-11-29, after the Gate 4 results were seen; Gate 6 itself was not run before this design was committed.
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from data import POLICY_START, RESULTS
from experiments import _clean, _rows
from features import build_features
from g4_calibration import interval, load_tuned, resample_weights
from g6_drift import PH_DELTA, load_thresholds, page_hinkley
from models import LGBMModel
from panel import GROUPS, drop_outages, load_panel

TABLES = RESULTS / "tables"
DAY = pd.Timedelta(days=1)
PERIODS = {"control": (pd.Timestamp("2024-01-07"), pd.Timestamp("2025-01-04")),
           "treatment": (pd.Timestamp("2025-01-05"), pd.Timestamp("2026-08-31"))}
SLIDING = {"sliding 4w": 4, "sliding 12w": 12, "sliding 26w": 26, "sliding 52w": 52}
STRATEGIES = ["frozen", "weekly full retrain", *SLIDING, "policy-aware", "drift-triggered", "fine-tuned"]
FINE_TUNE_TREES, FINE_TUNE_WEEKS, DRIFT_WEEKS = 25, 4, 52
WINDOWS = {"weeks 1-4": (1, 4), "weeks 5-13": (5, 13), "weeks 14-26": (14, 26), "weeks 27-52": (27, 52),
           "weeks 53-86 (2026)": (53, 87)}
BLOCK, N_BOOT, MARGIN = 28, 2000, 0.02


N_JOBS = 3                     # four runs share the machine


def lgbm(hp, policy=False):
    return LGBMModel(num_leaves=hp["lgbm_leaves"], n_estimators=hp["lgbm_trees"], policy=policy, n_jobs=N_JOBS)


def label_range(strategy, sunday, h):
    """Training labels for a refit on `sunday`: never later than sunday - h."""
    end = sunday - h * DAY
    if strategy in SLIDING:
        return end - (7 * SLIDING[strategy] - 1) * DAY, end
    if strategy == "drift-triggered":
        return end - (7 * DRIFT_WEEKS - 1) * DAY, end
    if strategy == "fine-tuned":
        return end - (7 * FINE_TUNE_WEEKS - 1) * DAY, end
    return None, end


def frozen_range(first, h):
    end = first - h * DAY
    return end - 363 * DAY, end


def fine_tune(model, rows, hp):
    """Continue boosting the current LightGBM with a few trees on recent labels."""
    X = model._X(rows)
    params = {**model.params, "n_estimators": FINE_TUNE_TREES}
    model.m = lgb.LGBMRegressor(**params).fit(X, rows["target"], init_model=model.m.booster_)
    return model


def daily_errors(pred, group):
    """Daily sums per group (all, inside, adjacent, outside): actual, absolute error, signed error."""
    p = pred.assign(g=pred.segment.map(group), ae=(pred.yhat - pred.y).abs(), error=pred.yhat - pred.y)
    parts = [p.assign(g="all"), p]
    return (pd.concat(parts).groupby(["date", "g"])[["y", "ae", "error"]].sum()
            .reset_index().rename(columns={"g": "group"}))


def run_strategy(strategy, df, wide, h, start, end, hp, ph_lambda=None, log=None):
    """Forecasts for one strategy over one period, refitting (or not) each Sunday."""
    out, model, residuals, seen = [], None, [], 0
    for sunday in pd.date_range(start, end, freq="7D"):
        week = _rows(df, sunday, min(sunday + 6 * DAY, end))
        refit = model is None
        if strategy == "frozen" or model is None:
            pass
        elif strategy == "drift-triggered":
            # Only errors whose actuals are known by now (date <= sunday - h) can raise an alarm.
            known = [r for d, r in residuals if d <= sunday - h * DAY]
            if len(known) > seen:
                alarms, _ = page_hinkley(np.array(known[seen:]), PH_DELTA, ph_lambda)
                refit = bool(alarms)
                seen = len(known) if refit else seen
        elif strategy == "fine-tuned":
            model = fine_tune(model, _clean(_rows(df, *label_range(strategy, sunday, h))), hp)
        else:
            refit = True
        if refit:
            if model is None:
                rng = frozen_range(start, h)
            elif strategy == "policy-aware" and sunday - h * DAY < POLICY_START + 13 * DAY:
                rng = label_range("weekly full retrain", sunday, h)
            else:
                rng = label_range(strategy, sunday, h)
            policy = strategy == "policy-aware" and model is not None and sunday - h * DAY >= POLICY_START + 13 * DAY
            model = lgbm(hp, policy=policy).fit(_clean(_rows(df, *rng)))
            if log is not None:
                log.append({"strategy": strategy, "sunday": sunday, "train_start": rng[0], "train_end": rng[1],
                            "policy_flag": policy})
        yhat = model.predict(week, wide)
        pred = week[["date", "segment", "y"]].assign(yhat=yhat)
        out.append(pred)
        if strategy == "drift-triggered":
            g = pred.groupby("date")[["y", "yhat"]].sum()
            residuals += list(zip(g.index, np.log(g.yhat / g.y)))
    return pd.concat(out, ignore_index=True)


def run(rule, h):
    wide, group = load_panel(rule, "zone")
    wide = wide.loc[:PERIODS["treatment"][1]]
    hp = load_tuned()
    ph_lambda = load_thresholds()[f"{rule}, h={h}"]["ph_lambda"]
    df = drop_outages(build_features(wide, h, use_lags=True, log1p=True))
    rows, log = [], []
    for period, (start, end) in PERIODS.items():
        done = {}
        for strategy in STRATEGIES:
            if period == "control" and strategy == "policy-aware":
                pred = done["weekly full retrain"]      # no post-policy labels yet: the same model
            else:
                pred = run_strategy(strategy, df, wide, h, start, end, hp, ph_lambda, log)
            done[strategy] = pred
            rows.append(daily_errors(pred, group).assign(rule=rule, h=h, period=period, strategy=strategy))
            print(f"{rule} h={h} {period} {strategy} done", flush=True)
    pd.concat(rows, ignore_index=True).to_csv(TABLES / f"g6_adaptation_daily_{rule}_h{h}.csv", index=False)
    pd.DataFrame(log).assign(rule=rule, h=h).to_csv(TABLES / f"g6_adaptation_fits_{rule}_h{h}.csv", index=False)


# ---------------------------------------------------------------- summaries
def week_index(dates, period):
    return (pd.DatetimeIndex(dates) - PERIODS[period][0]).days // 7 + 1


def gain_draws(frozen, other, weights):
    """Bootstrap draws of WAPE(frozen) - WAPE(other) on the same days (paired)."""
    return (weights @ (frozen.ae.to_numpy() - other.ae.to_numpy())) / (weights @ frozen.y.to_numpy())


def summarize():
    daily = pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in sorted(TABLES.glob("g6_adaptation_daily_*.csv"))])
    daily["week"] = week_index(daily.date, "control")
    daily.loc[daily.period == "treatment", "week"] = week_index(daily.date[daily.period == "treatment"], "treatment")
    metrics, gains = [], []
    for (rule, h, period, strategy, group), d in daily.groupby(["rule", "h", "period", "strategy", "group"]):
        for label, (a, b) in WINDOWS.items():
            q = d[d.week.between(a, b)]
            if len(q):
                metrics.append({"rule": rule, "h": h, "period": period, "strategy": strategy, "group": group,
                                "window": label, "WAPE": q.ae.sum() / q.y.sum(), "Bias": q.error.sum() / q.y.sum(),
                                "days": len(q)})
    pooled = daily[(daily.group == "all") & (daily.week <= 52)]
    for (rule, h), d in pooled.groupby(["rule", "h"]):
        frozen = {p: d[(d.period == p) & (d.strategy == "frozen")].sort_values("date") for p in PERIODS}
        rng = np.random.default_rng(0)
        weights = {p: resample_weights(len(frozen[p]), BLOCK, N_BOOT, rng) for p in PERIODS}
        for strategy in STRATEGIES[1:]:
            draws, point = {}, {}
            for p in PERIODS:
                s = d[(d.period == p) & (d.strategy == strategy)].sort_values("date")
                if not s.date.reset_index(drop=True).equals(frozen[p].date.reset_index(drop=True)):
                    raise ValueError("Strategies must cover the same days")
                draws[p] = gain_draws(frozen[p], s, weights[p])
                point[p] = (frozen[p].ae.sum() - s.ae.sum()) / frozen[p].y.sum()
            for name, pt, dr in (("gain, control", point["control"], draws["control"]),
                                 ("gain, treatment", point["treatment"], draws["treatment"]),
                                 ("excess gain (H3)", point["treatment"] - point["control"],
                                  draws["treatment"] - draws["control"])):
                lo, hi = interval(dr)
                gains.append({"rule": rule, "h": h, "strategy": strategy, "quantity": name,
                              "estimate": pt, "lo95": lo, "hi95": hi})
    metrics, gains = pd.DataFrame(metrics), pd.DataFrame(gains)
    metrics.to_csv(TABLES / "g6_adaptation_metrics.csv", index=False)
    gains.to_csv(TABLES / "g6_adaptation_gains.csv", index=False)
    recovery(daily).to_csv(TABLES / "g6_adaptation_recovery.csv", index=False)
    plot(daily)
    pd.set_option("display.width", 200)
    print((gains.set_index(["rule", "h", "strategy", "quantity"]) * 100).round(2).to_string())


def weekly_wape(d):
    w = d.groupby("week")[["ae", "y"]].sum()
    return (w.ae.rolling(4).sum() / w.y.rolling(4).sum()).dropna()


def recovery(daily):
    """Week at which a strategy's 4-week rolling WAPE first comes within 1 pp of its own control-year WAPE and stays
    there for four weekly steps. The earliest possible value is 4 (the first full window). Descriptive."""
    rows = []
    pooled = daily[daily.group == "all"]
    for (rule, h, strategy), d in pooled.groupby(["rule", "h", "strategy"]):
        c = d[(d.period == "control") & (d.week <= 52)]
        normal = c.ae.sum() / c.y.sum()
        curve = weekly_wape(d[d.period == "treatment"])
        ok = (curve <= normal + 0.01).astype(int)
        run4 = ok.rolling(4).sum() == 4
        week = int(run4.idxmax()) - 3 if run4.any() else np.nan
        rows.append({"rule": rule, "h": h, "strategy": strategy, "control_year_WAPE": normal,
                     "treatment_first_4w_WAPE": curve.iloc[0], "weeks_to_recover": week})
    return pd.DataFrame(rows)


def plot(daily):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = ["frozen", "weekly full retrain", "sliding 12w", "drift-triggered", "fine-tuned"]
    d = daily[(daily.group == "all") & (daily.h == 1)]
    rules = sorted(d.rule.unique())
    fig, axes = plt.subplots(1, len(rules), figsize=(6 * len(rules), 4), sharey=True, squeeze=False)
    for ax, rule in zip(axes[0], rules):
        for i, strategy in enumerate(shown):
            for period, style in (("treatment", "-"), ("control", ":")):
                c = weekly_wape(d[(d.rule == rule) & (d.strategy == strategy) & (d.period == period)])
                ax.plot(c.index, 100 * c.to_numpy(), style, color=f"C{i}",
                        label=strategy if period == "treatment" else None)
        ax.set(title=f"{rule}, 1 day ahead (solid: from 2025-01-05; dotted: from 2024-01-07)",
               xlabel="weeks since start of period", ylabel="WAPE, 4-week rolling (%)")
        ax.title.set_fontsize(9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "g6_recovery.png", dpi=150)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:] == ["summarize"]:
        summarize()
    else:
        sys.exit(__doc__)
