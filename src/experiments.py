"""Run all checkpoint experiments and write tables to results/tables.

E0  Hyperparameter selection on a pre-policy validation month (Oct 2024).
E1  Core question: models frozen before congestion pricing, scored on the 65 days
    before vs. the 65 days after go-live (2025-01-05), horizons h = 1, 7, 28.
E1b Placebo cutoffs (no policy change) to measure the "normal" pre->post error change.
E2  Walk-forward Jan 2025 - Aug 2026: frozen pre-policy models vs. monthly retraining.
E3  Segment breakdown (inside / crossing / outside the zone) from E1 and E2.
"""
import json
import sys
import time
import numpy as np
import pandas as pd

from data import load_daily, cutoff_split, POLICY_START, RESULTS, SEGMENTS
from features import build_features
from models import SeasonalNaive, WeekdayClimatology, RidgeModel, LGBMModel
from evaluate import metrics, bootstrap_wape_diff, bootstrap_wape_ci

TABLES = RESULTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
HORIZONS = [1, 7, 28]
HP = {}  # filled by E0
# Fixed baseline settings for E1: never consume October tuning, which overlaps
# or follows the early placebo windows. These are diagnostic, not a holdout claim.
E1_HPARAMS = {"ridge_alpha": 1.0, "lgbm_leaves": 15, "lgbm_trees": 400}


class FeatureCache:
    def __init__(self, wide):
        self.wide, self.c = wide, {}

    def get(self, h, kind):
        """calendar | lags | norm; '_robust' cleans inputs, '_flags' adds observed anomaly diagnostics."""
        key = (h, kind)
        if key not in self.c:
            base = kind.removesuffix("_robust").removesuffix("_flags")
            self.c[key] = build_features(self.wide, h, use_lags=base != "calendar", normalize=base == "norm",
                                         robust=kind.endswith("_robust"), anomaly_flags=kind.endswith("_flags"))
        return self.c[key]


def model_zoo(h, hparams=None):
    """(model, feature kind). Kinds: calendar (no lags), lags (log level), norm (level-normalized)."""
    settings = HP if hparams is None else hparams
    a, nl, ne = settings.get("ridge_alpha", 1.0), settings.get("lgbm_leaves", 15), settings.get("lgbm_trees", 400)
    return [
        (SeasonalNaive(h), "calendar"),
        (WeekdayClimatology(), "calendar"),
        (RidgeModel(alpha=a, label="Ridge, calendar only"), "calendar"),
        (RidgeModel(alpha=a), "lags"),
        (LGBMModel(num_leaves=nl, n_estimators=ne), "lags"),
        (RidgeModel(alpha=a, normalize=True), "norm"),
        (LGBMModel(normalize=True, num_leaves=nl, n_estimators=ne), "norm"),
    ]


def policy_zoo(h):
    """Same learned models + a post-policy indicator. Only meaningful once post-policy data is in training."""
    a, nl, ne = HP.get("ridge_alpha", 1.0), HP.get("lgbm_leaves", 15), HP.get("lgbm_trees", 400)
    return [
        (RidgeModel(alpha=a, label="Ridge, calendar only", policy=True), "calendar"),
        (RidgeModel(alpha=a, policy=True), "lags"),
        (LGBMModel(num_leaves=nl, n_estimators=ne, policy=True), "lags"),
        (RidgeModel(alpha=a, normalize=True, policy=True), "norm"),
        (LGBMModel(normalize=True, num_leaves=nl, n_estimators=ne, policy=True), "norm"),
    ]


def _rows(df, start, end):
    m = df["date"] <= end
    if start is not None:
        m &= df["date"] >= start
    return df[m]


def _clean(df):
    feat = [c for c in df.columns if c.startswith("lag_") or c in ("roll28", "ref", "target")]
    return df.dropna(subset=[c for c in feat if df[c].notna().any()] or None)


def fit_predict(fc, h, train_rng, test_rngs, zoo=None):
    out = []
    for model, kind in (zoo or model_zoo(h)):
        df = fc.get(h, kind)
        tr = _clean(_rows(df, *train_rng))
        model.fit(tr)
        for period, rng in test_rngs.items():
            te = _rows(df, *rng)
            if model.needs_features:
                te = _clean(te)
            yhat = model.predict(te, fc.wide)
            out.append(pd.DataFrame({"model": model.name, "h": h, "period": period, "date": te["date"].values,
                                     "segment": te["segment"].values, "y": te["y"].values, "yhat": yhat}))
    return pd.concat(out, ignore_index=True)


def summarize(pred, by):
    rows = []
    for key, g in pred.groupby(by, sort=False):
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), **metrics(g.y, g.yhat)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E0
def e0_tune(fc):
    """Record origin-safe October tuning separately; preserve legacy settings."""
    start, end = pd.Timestamp("2024-10-01"), pd.Timestamp("2024-10-31")
    va = {"val": (start, end)}
    res, protocol = [], []
    for h in HORIZONS:
        tr = (None, start - pd.Timedelta(days=h))
        protocol.append({"h": h, "train_end": tr[1], "validation_start": start, "validation_end": end})
        for a in [1, 10, 100, 300, 1000]:
            for norm in [False, True]:
                p = fit_predict(fc, h, tr, va, [(RidgeModel(alpha=a, normalize=norm), "norm" if norm else "lags")])
                res.append({"family": "ridge", "param": a, "norm": norm, "h": h, "WAPE": metrics(p.y, p.yhat)["WAPE"]})
        for nl in [7, 15, 31]:
            for ne in [200, 400]:
                for norm in [False, True]:
                    p = fit_predict(fc, h, tr, va, [(LGBMModel(normalize=norm, num_leaves=nl, n_estimators=ne),
                                                     "norm" if norm else "lags")])
                    res.append({"family": "lgbm", "param": f"{nl}/{ne}", "norm": norm, "h": h,
                                "WAPE": metrics(p.y, p.yhat)["WAPE"]})
    res = pd.DataFrame(res)
    res.to_csv(TABLES / "e0_tuning_origin_safe.csv", index=False)
    pd.DataFrame(protocol).to_csv(TABLES / "e0_protocol.csv", index=False)
    avg = res.groupby(["family", "param"])["WAPE"].mean()
    nl, ne = avg["lgbm"].idxmin().split("/")
    selected = {"ridge_alpha": float(avg["ridge"].idxmin()), "lgbm_leaves": int(nl), "lgbm_trees": int(ne)}
    with open(TABLES / "e0_selected_origin_safe.json", "w") as handle:
        json.dump(selected, handle, indent=2)
    print("E0 origin-safe selection", selected)



# ---------------------------------------------------------------- E1 / E1b
def _holiday_period(dates):
    """Thanksgiving week (Mon-Sun) and Dec 20 - Jan 2: excluded in the robustness variant."""
    d = pd.DatetimeIndex(dates)
    md = d.month * 100 + d.day
    xmas = (md >= 1220) | (md <= 102)
    tg = np.zeros(len(d), bool)
    for y in set(d.year):
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        th = nov[nov.day_of_week == 3][3]
        tg |= (d >= th - pd.Timedelta(days=3)) & (d <= th + pd.Timedelta(days=3))
    return np.asarray(xmas | tg)


CUTOFFS = {  # name -> (cutoff, train_start, is_real)
    "REAL 2025-01-05": (POLICY_START, None, True),
    "placebo 2024-09-01": (pd.Timestamp("2024-09-01"), None, False),
    "placebo 2024-10-01": (pd.Timestamp("2024-10-01"), None, False),
    "placebo 2026-01-05": (pd.Timestamp("2026-01-05"), pd.Timestamp("2025-03-01"), False),
}


def e1_cutoffs(fc, fixed_baseline=False):
    """Freeze at the first pre-window origin; optionally isolate untuned E1 settings.

    Both windows share one fit. Demand inputs can advance with each target's
    origin, but training labels cannot. January 2026 is a post-policy diagnostic,
    not an untreated historical control.
    """
    prefix = "e1_fixed_baseline" if fixed_baseline else "e1"
    settings = E1_HPARAMS if fixed_baseline else HP
    preds, protocol = [], []
    for name, (cut, tstart, _) in CUTOFFS.items():
        sp = cutoff_split(cut, train_start=tstart)
        for h in HORIZONS:
            train = (sp["train"][0], sp["pre"][0] - pd.Timedelta(days=h))
            p = fit_predict(fc, h, train, {"pre": sp["pre"], "post": sp["post"]},
                            model_zoo(h, settings))
            p["cutoff"] = name
            preds.append(p)
            protocol.append({"cutoff": name, "h": h, "train_start": train[0], "train_end": train[1],
                             "pre_start": sp["pre"][0], "pre_end": sp["pre"][1],
                             "post_start": sp["post"][0], "post_end": sp["post"][1],
                             "settings_source": ("fixed E1 baseline; no E0 tuning" if fixed_baseline else
                                                 "legacy checkpoint settings; diagnostic only"), **settings,
                             "interpretation": "post-policy diagnostic" if cut > POLICY_START else
                                               "real cutoff" if cut == POLICY_START else "pre-policy placebo"})
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(TABLES / f"{prefix}_predictions.parquet")
    pd.DataFrame(protocol).to_csv(TABLES / f"{prefix}_protocol.csv", index=False)

    summ = summarize(pred, ["cutoff", "model", "h", "period"])
    summ.to_csv(TABLES / f"{prefix}_metrics.csv", index=False)

    deg = []
    for (cut, model, h), g in pred.groupby(["cutoff", "model", "h"], sort=False):
        pre, post = g[g.period == "pre"], g[g.period == "post"]
        d, lo, hi = bootstrap_wape_diff(pre, post, n_boot=2000)
        mp, mq = metrics(pre.y, pre.yhat), metrics(post.y, post.yhat)
        hx = lambda x: x[~_holiday_period(x.date)]
        mpx, mqx = metrics(hx(pre).y, hx(pre).yhat), metrics(hx(post).y, hx(post).yhat)
        dx, lox, hix = bootstrap_wape_diff(hx(pre), hx(post), n_boot=2000)
        deg.append({"WAPE_pre_xhol": mpx["WAPE"], "WAPE_post_xhol": mqx["WAPE"], "dWAPE_xhol": dx,
                    "dWAPE_xhol_lo": lox, "dWAPE_xhol_hi": hix, "Bias_pre_xhol": mpx["Bias"], "Bias_post_xhol": mqx["Bias"],"cutoff": cut, "model": model, "h": h, "WAPE_pre": mp["WAPE"], "WAPE_post": mq["WAPE"],
                    "dWAPE": d, "dWAPE_lo": lo, "dWAPE_hi": hi, "Bias_pre": mp["Bias"], "Bias_post": mq["Bias"]})
    deg = pd.DataFrame(deg)
    deg.to_csv(TABLES / f"{prefix}_degradation.csv", index=False)

    seg = summarize(pred[pred.cutoff == "REAL 2025-01-05"], ["model", "h", "period", "segment"])
    seg.to_csv(TABLES / ("e1_fixed_baseline_segment_metrics.csv" if fixed_baseline else
                             "e3_segment_metrics_real_cutoff.csv"), index=False)
    return pred, deg


def load_hparams():
    """Reuse the E0 selection (results/tables/e0_selected_hparams.json) without re-tuning."""
    with open(TABLES / "e0_selected_hparams.json") as handle:
        HP.update(json.load(handle))
    return HP


def walkforward_retrain(fc, h, zoo, end=None, train_days=None):
    """Monthly-retrain walk-forward over Jan 2025 .. end for an arbitrary zoo.
    train_days=None -> expanding window; otherwise a sliding window of that many days."""
    end = end or fc.wide.index.max()
    out = []
    for m0 in pd.date_range("2025-01-01", end, freq="MS"):
        start = max(m0, POLICY_START)
        m1 = min(m0 + pd.offsets.MonthEnd(0), end)
        origin = start - pd.Timedelta(days=h)
        tstart = origin - pd.Timedelta(days=train_days - 1) if train_days else None
        out.append(fit_predict(fc, h, (tstart, origin), {"wf": (start, m1)}, zoo))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- E2
def e2_walkforward(fc, horizons=(1, 7, 28)):
    end = fc.wide.index.max()
    months = pd.date_range("2025-01-01", end, freq="MS")
    preds = []
    for h in horizons:
        # Frozen: fit only on labels available at the first h-step forecast origin.
        frozen = fit_predict(fc, h, (None, POLICY_START - pd.Timedelta(days=h)), {"wf": (POLICY_START, end)})
        frozen["strategy"] = "frozen"
        preds.append(frozen)
        # Retrained at the start of every month on all data observable at the first forecast origin.
        for m0 in months:
            start = max(m0, POLICY_START)
            m1 = min(m0 + pd.offsets.MonthEnd(0), end)
            origin = start - pd.Timedelta(days=h)
            p = fit_predict(fc, h, (None, origin), {"wf": (start, m1)})
            p["strategy"] = "monthly retrain"
            preds.append(p)
            if origin >= POLICY_START + pd.Timedelta(days=13):  # need >= 2 weeks of post data to fit the flag
                q = fit_predict(fc, h, (None, origin), {"wf": (start, m1)}, policy_zoo(h))
            else:  # not enough post-policy data yet: fall back to the plain retrain for this month
                q = p[p.model.isin({m.name for m, _ in policy_zoo(h)})].copy()
            q["strategy"] = "monthly retrain + policy flag"
            preds.append(q)
    pred = pd.concat(preds, ignore_index=True)
    pred = pred[~((pred.strategy == "monthly retrain") & pred.model.isin(["Seasonal naive"]))]  # identical to frozen
    pred.to_parquet(TABLES / "e2_predictions.parquet")
    pred["month"] = pred["date"].dt.to_period("M").astype(str)
    summarize(pred, ["strategy", "model", "h", "month"]).to_csv(TABLES / "e2_monthly_metrics.csv", index=False)

    pred["window"] = np.where(pred.date < "2025-07-01", "2025 H1 (Jan 5-Jun)",
                      np.where(pred.date < "2026-01-01", "2025 H2", "2026 Jan-Aug"))
    summ = summarize(pred, ["strategy", "model", "h", "window"])
    summ.to_csv(TABLES / "e2_window_metrics.csv", index=False)
    summarize(pred, ["strategy", "model", "h", "window", "segment"]).to_csv(
        TABLES / "e3_segment_metrics_walkforward.csv", index=False)
    return pred


if __name__ == "__main__":
    t0 = time.time()
    wide = load_daily()
    fc = FeatureCache(wide)
    if "--fixed-e1" in sys.argv[1:]:
        e1_cutoffs(fc, fixed_baseline=True)
        sys.exit(0)
    e0_tune(fc)
    load_hparams()
    e1_cutoffs(fc); print(f"E1 done {time.time()-t0:.0f}s")
    e2_walkforward(fc); print(f"E2 done {time.time()-t0:.0f}s")
