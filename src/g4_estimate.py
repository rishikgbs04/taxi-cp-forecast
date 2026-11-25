"""Gate 4: year-over-year transitions for H1 (excess degradation) and H2 (spatial concentration).

    python src/g4_estimate.py tune       October 2023 tuning (pre-policy data only)
    python src/g4_estimate.py coverage   interval coverage on simulated no-change data, and calibration
    python src/g4_estimate.py power      chance of "supported" when a known shift is added
    python src/g4_estimate.py estimate   H1 and H2; refuses to run until docs/protocol.md is signed

Every arm trains on the 364 days ending at first target - h and is scored, frozen, on the next
364 target days. All arms start on a Sunday, so weekdays match. Definitions are in docs/protocol.md.
"""
import json
import re
import sys

import numpy as np
import pandas as pd

from data import RESULTS, ROOT
from evaluate import _block_idx, metrics
from experiments import _clean, _rows
from features import HOLIDAY_V2, build_features
from ingest_tlc import RULES
from models import LGBMModel, RidgeModel, SeasonalNaive, WeekdayClimatology
from panel import GROUPS, OUTAGES, drop_outages, load_exposure, load_panel

TABLES = RESULTS / "tables"
DAY = pd.Timedelta(days=1)
HORIZONS, DAYS = [1, 7, 28], 364
ARMS = {"2022-23": pd.Timestamp("2023-01-08"), "2023-24": pd.Timestamp("2024-01-07"),
        "2024-25": pd.Timestamp("2025-01-05"), "2025-26": pd.Timestamp("2026-01-04")}
CONTROL, TREATMENT = "2023-24", "2024-25"
SHORT_DAYS = 240                                  # 2026-01-04 .. 2026-08-31
PRE_POLICY_END = pd.Timestamp("2024-12-28")       # before the fare-recording change
PRIMARY_RULE, PRIMARY_H, PRIMARY_MODELS = "inclusive", 1, ["LightGBM"]
SIMULATED_MODELS = ["Weekday mean", "LightGBM"]   # coverage is also shown for the level reference
EVENT_WINDOWS = {"1-7": (1, 7), "8-28": (8, 28), "29-90": (29, 90), "91-364": (91, 364)}
BLOCK, N_BOOT, MARGIN, ALPHA = 28, 2000, 0.02, 0.05
RIDGE_GRID, LEAVES, TREES = [10, 100, 300, 1000, 3000, 10000], [7, 15, 31], [200, 400]
HPARAMS = TABLES / "g4_selected_hparams.json"


# ---------------------------------------------------------------- sign-off
def unsigned(text: str) -> list[str]:
    """Members whose sign-off cell in the protocol holds no date."""
    rows = re.findall(r"^\| (Rishik|Nitin|Akarsh) \|(.*)\|\s*$", text, flags=re.M)
    signed = {name for name, cell in rows if re.search(r"\d{4}-\d{2}-\d{2}", cell)}
    return [m for m in ("Rishik", "Nitin", "Akarsh") if m not in signed]


def require_signoff(path=ROOT / "docs" / "protocol.md"):
    missing = unsigned(path.read_text(encoding="utf-8"))
    if missing:
        sys.exit(f"Stopped: docs/protocol.md is not signed by {', '.join(missing)}.")


# ---------------------------------------------------------------- fitting
def train_range(first, h):
    end = first - h * DAY
    return end - (DAYS - 1) * DAY, end


def target_range(first, days=DAYS):
    return first, first + (days - 1) * DAY


def frames(wide, h):
    return {kind: drop_outages(build_features(wide, h, use_lags=kind != "calendar", normalize=kind == "norm",
                                              log1p=True)) for kind in ("calendar", "lags", "norm")}


def zoo(h, hp, extra=()):
    a, size = hp["ridge_alpha"], {"num_leaves": hp["lgbm_leaves"], "n_estimators": hp["lgbm_trees"]}
    return [(SeasonalNaive(h), "calendar"), (WeekdayClimatology(), "calendar"),
            (RidgeModel(alpha=a, label="Ridge, calendar only", extra=extra), "calendar"),
            (RidgeModel(alpha=a, extra=extra), "lags"), (LGBMModel(extra=extra, **size), "lags"),
            (RidgeModel(alpha=a, normalize=True, extra=extra), "norm"),
            (LGBMModel(normalize=True, extra=extra, **size), "norm")]


def predict_arm(fr, wide, first, h, models, days=DAYS):
    """Frozen forecasts for one arm, long format."""
    out = []
    for model, kind in models:
        test = _rows(fr[kind], *target_range(first, days))
        if test.date.nunique() != len(pd.date_range(*target_range(first, days)).difference(OUTAGES)):
            raise ValueError(f"arm {first.date()} does not cover {days} target days")
        model.fit(_clean(_rows(fr[kind], *train_range(first, h))))
        yhat = np.asarray(model.predict(test, wide), float)
        if not np.isfinite(yhat).all():
            raise ValueError(f"{model.name}: non-finite forecasts for {first.date()}")
        out.append(test[["date", "segment", "y"]].assign(model=model.name, yhat=yhat))
    return pd.concat(out, ignore_index=True)


def load_tuned():
    return json.loads(HPARAMS.read_text())


# ---------------------------------------------------------------- estimands
# An arm is summarised as an array [day, group, (abs error, actual)]; groups follow GROUPS.
IN, ADJ, OUT = (GROUPS.index(g) for g in ("inside", "adjacent", "outside"))
ESTIMANDS = ["H1", "H2", "adjacent - outside"]


def daily_array(pred, group):
    """Outage days keep their calendar position with zero error and zero demand, so blocks stay calendar blocks."""
    p = pred.assign(g=pred.segment.map(group), ae=(pred.yhat - pred.y).abs())
    wide = p.pivot_table(index="date", columns="g", values=["ae", "y"], aggfunc="sum").sort_index()
    days = pd.date_range(wide.index.min(), wide.index.max())
    if len(days.difference(wide.index).difference(OUTAGES)):
        raise ValueError("missing target days that are not recorded outages")
    return np.stack([wide[c].reindex(index=days, columns=GROUPS, fill_value=0.0).to_numpy(float)
                     for c in ("ae", "y")], axis=2)


def resample_weights(n, block, n_boot, rng):
    """[draw, day] counts from a moving-block bootstrap over days."""
    idx = _block_idx(n, block, rng, n_boot)
    flat = (idx + np.arange(n_boot)[:, None] * n).ravel()
    return np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n).astype(float)


def arm_wape(arm, weights):
    """[draw, ..., (total, inside, adjacent, outside)] WAPE; pass ones for the point estimate.

    Any axes between day and group (models, say) are kept."""
    s = (weights @ arm.reshape(len(arm), -1)).reshape(len(weights), *arm.shape[1:])
    s = np.concatenate([s.sum(axis=-2, keepdims=True), s], axis=-2)
    return s[..., 0] / s[..., 1]


def contrasts(w):
    """[draw, ..., estimand] from [draw, ..., group] WAPE."""
    g = w[..., 1:]
    return np.stack([w[..., 0], g[..., IN] - g[..., OUT], g[..., ADJ] - g[..., OUT]], axis=-1)


def excess(control, treatment, block=BLOCK, n_boot=N_BOOT, seed=0):
    """Point estimates and bootstrap draws of H1, H2 and adjacent minus outside.

    Days are resampled in blocks with all units together, independently in the two arms."""
    rng = np.random.default_rng(seed)
    point, draws = 0.0, 0.0
    for sign, arm in ((1, treatment), (-1, control)):
        n = len(arm)
        point = point + sign * contrasts(arm_wape(arm, np.ones((1, n))))[0]
        draws = draws + sign * contrasts(arm_wape(arm, resample_weights(n, block, n_boot, rng)))
    return point, draws


def widen(point, draws, factor):
    """Scale the bootstrap spread around the estimate (simulation-calibrated intervals)."""
    return point + factor * (draws - point)


def load_factors():
    f = pd.read_csv(TABLES / "g4_calibration.csv")
    return f.set_index(["h", "model", "estimand"])["factor"].to_dict()


def interval(draws, alpha=ALPHA):
    return np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def p_value(draws):
    n = len(draws)
    return min(1.0, 2 * (1 + min((draws <= 0).sum(), (draws >= 0).sum())) / (n + 1))


def holm(cells):
    """cells: name -> (point, draws). Adds Holm p-values, adjusted intervals and the protocol decision.

    The k-th smallest p-value of m gets the 1 - alpha / (m - k + 1) interval. Testing stops at the
    first interval that covers zero; later cells cannot then be called different from zero."""
    m = len(cells)
    order = sorted(cells, key=lambda c: (p_value(cells[c][1]), -abs(cells[c][0]) / max(cells[c][1].std(), 1e-12)))
    rows, running, stopped = [], 0.0, False
    for k, name in enumerate(order):
        point, draws = cells[name]
        lo, hi = interval(draws, ALPHA / (m - k))
        running = max(running, min(1.0, (m - k) * p_value(draws)))
        stopped = stopped or lo <= 0 <= hi
        rows.append({"cell": name, "estimate": point, "lo95": interval(draws)[0], "hi95": interval(draws)[1],
                     "lo_adj": lo, "hi_adj": hi, "p_holm": running, "decision": decide(lo, hi, stopped)})
    return pd.DataFrame(rows).set_index("cell").loc[list(cells)].reset_index()


def decide(lo, hi, stopped=False):
    inside = -MARGIN <= lo and hi <= MARGIN
    if not stopped and lo > 0:
        return "supported, small" if inside else "supported"
    if inside or (not stopped and hi < 0):
        return "not supported"
    return "cannot tell"


# ---------------------------------------------------------------- tuning
def tune():
    """October 2023 on the zone panel, primary rule, averaged over horizons and level-normalization."""
    wide, _ = load_panel(PRIMARY_RULE, "zone")
    first, days, rows = pd.Timestamp("2023-10-01"), 31, []
    for h in HORIZONS:
        fr = frames(wide, h)
        for norm in (False, True):
            grid = [("ridge", str(a), RidgeModel(alpha=a, normalize=norm)) for a in RIDGE_GRID]
            grid += [("lgbm", f"{nl}/{nt}", LGBMModel(normalize=norm, num_leaves=nl, n_estimators=nt))
                     for nl in LEAVES for nt in TREES]
            for family, param, model in grid:
                p = predict_arm(fr, wide, first, h, [(model, "norm" if norm else "lags")], days)
                rows.append({"family": family, "param": param, "norm": norm, "h": h,
                             "WAPE": metrics(p.y, p.yhat)["WAPE"]})
        print("tuned h", h, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "g4_tuning.csv", index=False)
    avg = res.groupby(["family", "param"])["WAPE"].mean()
    nl, nt = avg["lgbm"].idxmin().split("/")
    best = {"ridge_alpha": float(avg["ridge"].idxmin()), "lgbm_leaves": int(nl), "lgbm_trees": int(nt)}
    HPARAMS.write_text(json.dumps(best, indent=2))
    print(avg.round(5).to_string(), "\nselected", best)


# ---------------------------------------------------------------- coverage simulation
HAR = [1, 7, 28]      # yesterday, last week's mean, last four weeks' mean
MAX_ROOT = 0.99       # largest persistence allowed after bias correction


def fit_process(x, dates):
    """Weekday means, HAR coefficients and joint residuals of a [day, series] array. Gaps are not bridged."""
    s = pd.DataFrame(x, index=dates).reindex(pd.date_range(dates[0], dates[-1]))
    z = s - s.groupby(s.index.dayofweek).transform("mean")
    lagged = np.stack([z.shift(1).rolling(k).mean().to_numpy() for k in HAR], axis=2)
    z = z.to_numpy()
    ok = np.isfinite(z).all(axis=1) & np.isfinite(lagged).all(axis=(1, 2))
    coef, resid = [], []
    for j in range(z.shape[1]):
        X = np.column_stack([np.ones(ok.sum()), lagged[ok, j]])
        b, *_ = np.linalg.lstsq(X, z[ok, j], rcond=None)
        coef.append(b[1:])
        resid.append(z[ok, j] - X @ b)
    resid = np.column_stack(resid)
    return {"coef": np.array(coef), "resid": resid - resid.mean(axis=0),
            "weekday": s.groupby(s.index.dayofweek).mean().to_numpy()}


def largest_root(coef):
    """Modulus of the largest autoregressive root of one series; below 1 means stationary."""
    phi = np.zeros(max(HAR))
    for c, k in zip(coef, HAR):
        phi[:k] += c / k
    return np.abs(np.roots(np.r_[1, -phi])).max()


def error_process(arrays, dates, n_rep=200, seed=0):
    """Fit the daily process that coverage is simulated from.

    State: log actual by group, then log(abs error / actual) by model and group. Each series has weekday
    means and its own autoregression on HAR means; residual days are resampled jointly, so dependence
    between groups and models is kept. Least squares understates persistence in one year of data, so the
    coefficients get a bootstrap bias correction, shrunk where it would push the root above MAX_ROOT."""
    first = next(iter(arrays.values()))
    with np.errstate(divide="ignore", invalid="ignore"):          # outage days are zeros: treat them as gaps
        x = np.column_stack([np.log(first[:, :, 1])] + [np.log(a[:, :, 0] / a[:, :, 1]) for a in arrays.values()])
    x[~np.isfinite(x)] = np.nan
    proc = {**fit_process(x, dates), "models": list(arrays)}
    n = int(np.isfinite(x).all(axis=1).sum())                     # days with data
    sunday = pd.date_range("2023-01-01", periods=n)
    sims = simulate(proc, n_rep, n, np.random.default_rng(seed))
    bias = np.mean([fit_process(q, sunday)["coef"] for q in sims], axis=0) - proc["coef"]
    coef = proc["coef"].copy()
    for j, c in enumerate(proc["coef"]):
        share = 1.0
        while share > 0 and largest_root(c - share * bias[j]) > MAX_ROOT:
            share = round(share - 0.05, 2)
        coef[j] = c - max(share, 0.0) * bias[j]
    return {**proc, "coef": coef, "uncorrected": proc["coef"]}


def simulate(proc, n_sim, days, rng, burn=1000):
    """[sim, day, series] draws starting on a Sunday; all sims share one distribution, so the truth is zero."""
    coef, k = proc["coef"], proc["coef"].shape[0]
    z = np.zeros((n_sim, burn + days, k))
    pick = rng.integers(0, len(proc["resid"]), size=(n_sim, burn + days))
    for t in range(max(HAR), burn + days):
        mean = sum(coef[:, i] * z[:, t - lag:t].mean(axis=1) for i, lag in enumerate(HAR))
        z[:, t] = mean + proc["resid"][pick[:, t]]
    dow = (6 + np.arange(days)) % 7
    return z[:, burn:] + proc["weekday"][dow]


def to_array(x, n_models):
    """Simulated state -> [sim, day, model, group, (abs error, actual)]."""
    g = len(GROUPS)
    y = np.exp(x[..., None, :g])
    ratio = np.exp(x[..., g:]).reshape(*x.shape[:2], n_models, g)
    return np.stack([y * ratio, np.broadcast_to(y, ratio.shape)], axis=-1)


def null_sims(proc, n_sim, year_sd=0.0, block=BLOCK, n_boot=N_BOOT, seed=0, shift=0.0):
    """Yield (point, draws), [model, estimand] and [draw, model, estimand], when both arms share one process.

    shift (scalar or one value per group) is added to the treatment arm's WAPE, for power checks.

    year_sd adds one random level of log error per simulated year, shared by all groups and models.
    It is a stress test for variation the bootstrap cannot see."""
    rng = np.random.default_rng(seed)
    arms = [simulate(proc, n_sim, DAYS, rng) for _ in range(2)]
    for x in arms:
        x[..., len(GROUPS):] += rng.normal(0, year_sd, (n_sim, 1, 1))
    for i in range(n_sim):
        c, t = (to_array(x[i:i + 1], len(proc["models"]))[0] for x in arms)
        t[..., 0] += np.asarray(shift) * t[..., 1]
        yield excess(c, t, block, n_boot, seed=rng.integers(2**32))


def calibrate(proc, n_sim, seed):
    """Factor per model and estimand that makes the 95% interval cover zero in 95% of null simulations."""
    ratio = [np.abs(p) / (np.subtract(*np.percentile(d, [97.5, 2.5], axis=0)) / 2)
             for p, d in null_sims(proc, n_sim, seed=seed)]
    return np.maximum(1.0, np.quantile(ratio, 0.95, axis=0))


def coverage_run(proc, n_sim=1000, year_sd=0.0, block=BLOCK, seed=0, factor=None, shift=0.0):
    """Coverage of 95% intervals and, for the primary cells only, Holm decisions when both arms share one process."""
    use = [(i, n, j, e) for i, n in enumerate(proc["models"]) for j, e in enumerate(ESTIMANDS[:2])
           if n in SIMULATED_MODELS]
    primary = [f"{e} {n}" for _, n, _, e in use if n in PRIMARY_MODELS]
    hit, width, decisions = [], [], []
    for point, draws in null_sims(proc, n_sim, year_sd, block, seed=seed, shift=shift):
        if factor is not None:
            draws = widen(point, draws, factor)
        cells = {f"{e} {n}": (point[i, j], draws[:, i, j]) for i, n, j, e in use}
        iv = {k: interval(d) for k, (_, d) in cells.items()}
        hit.append({k: lo <= 0 <= hi for k, (lo, hi) in iv.items()})
        width.append({k: (hi - lo) / 2 for k, (lo, hi) in iv.items()})
        decisions.append(holm({k: cells[k] for k in primary}).set_index("cell").decision)
    d = pd.DataFrame(decisions).reset_index(drop=True)
    yes = d.isin(["supported", "supported, small"])
    return pd.DataFrame({"coverage95": pd.DataFrame(hit).mean(), "mean_half_width": pd.DataFrame(width).mean(),
                         "supported": yes.mean(), "not_supported": (d == "not supported").mean(),
                         "cannot_tell": (d == "cannot tell").mean(),
                         "any_false_support": pd.Series(yes.any(axis=1).mean(), yes.columns),
                         "sims": n_sim}).rename_axis("cell").reset_index()


def pre_policy_process(fr, wide, group, arm, h):
    """Error process of one pre-policy arm, from targets up to PRE_POLICY_END."""
    days = min(DAYS, (PRE_POLICY_END - ARMS[arm]).days + 1)
    pred = predict_arm(fr, wide, ARMS[arm], h, zoo(h, load_tuned()), days)
    by = {n: daily_array(p, group) for n, p in pred.groupby("model", sort=False)}
    return error_process(by, pd.date_range(pred.date.min(), pred.date.max()))


def power(n_sim=300):
    """Share of simulations called "supported" after Holm, for known shifts and calibrated intervals."""
    wide, group = load_panel(PRIMARY_RULE, "zone")
    wide = wide[:PRE_POLICY_END]
    fr, f, out = frames(wide, PRIMARY_H), load_factors(), []
    for arm in ("2022-23", "2023-24"):
        proc = pre_policy_process(fr, wide, group, arm, PRIMARY_H)
        factor = np.array([[f[PRIMARY_H, m, e] for e in ESTIMANDS] for m in proc["models"]])
        for pp in (1, 2, 3, 5, 10):
            for where, shift in (("all zones", pp / 100), ("inside only", pp / 100 * (np.array(GROUPS) == "inside"))):
                c = coverage_run(proc, n_sim, seed=3, factor=factor, shift=shift)
                c = c.dropna(subset="supported")
                out.append(c[["cell", "supported", "not_supported", "cannot_tell", "sims"]].assign(
                    error_process=arm, shift_pp=pp, where=where))
        print(arm, "done", flush=True)
    out = pd.concat(out, ignore_index=True)
    out.to_csv(TABLES / "g4_power.csv", index=False)
    print(out.pivot_table(index=["where", "cell", "error_process"], columns="shift_pp", values="supported").to_string())


def coverage(n_sim=1000):
    """Coverage before and after calibration. Uses targets up to PRE_POLICY_END only and never forms a
    difference between real arms."""
    wide, group = load_panel(PRIMARY_RULE, "zone")
    wide = wide[:PRE_POLICY_END]
    procs, factors, out = {}, [], []
    for h in HORIZONS:
        fr = frames(wide, h)
        for arm in ("2022-23", "2023-24"):
            proc = pre_policy_process(fr, wide, group, arm, h)
            procs[h, arm] = proc, calibrate(proc, n_sim, seed=1)
            print(h, arm, "persistence, fitted -> corrected", flush=True)
            for i, m in enumerate(proc["models"]):
                if m in SIMULATED_MODELS:
                    at = slice(len(GROUPS) * (i + 1), len(GROUPS) * (i + 2))
                    print("  ", m, *(proc[c][at].sum(axis=1).round(2) for c in ("uncorrected", "coef")), flush=True)
        worst = np.maximum(procs[h, "2022-23"][1], procs[h, "2023-24"][1])
        factors += [{"h": h, "model": m, "estimand": e, "factor_2022-23": procs[h, "2022-23"][1][i, j],
                     "factor_2023-24": procs[h, "2023-24"][1][i, j], "factor": worst[i, j]}
                    for i, m in enumerate(proc["models"]) for j, e in enumerate(ESTIMANDS)]
    pd.DataFrame(factors).to_csv(TABLES / "g4_calibration.csv", index=False)
    print(pd.DataFrame(factors).round(2).to_string(), flush=True)
    for arm in ("2022-23", "2023-24"):
        proc, own = procs[PRIMARY_H, arm]
        other = procs[PRIMARY_H, "2023-24" if arm == "2022-23" else "2022-23"][1]
        used = np.maximum(own, other)
        for label, kw in {"28-day blocks": {}, "7-day blocks": {"block": 7}, "56-day blocks": {"block": 56},
                          "91-day blocks": {"block": 91}, "calibrated": {"factor": used},
                          "calibrated on the other year": {"factor": other},
                          "calibrated, year sd 0.05": {"factor": used, "year_sd": 0.05},
                          "calibrated, year sd 0.10": {"factor": used, "year_sd": 0.10}}.items():
            r = coverage_run(proc, n_sim, seed=2, **kw)     # fresh draws, not those used to calibrate
            out.append(r.assign(method=label, error_process=arm))
            print(arm, label, "\n", r.round(3).to_string(), flush=True)
    pd.concat(out, ignore_index=True).to_csv(TABLES / "g4_coverage.csv", index=False)


# ---------------------------------------------------------------- estimates (after sign-off only)
def metric_rows(pred, group, keys):
    p = pred.assign(group=pred.segment.map(group))
    parts = [p.assign(group="all"), p]
    return [{**keys, "model": m, "group": g, **metrics(q.y, q.yhat)}
            for part in parts for (m, g), q in part.groupby(["model", "group"], sort=False)]


def excess_rows(control, treatment, group, keys, blocks=(BLOCK, 7), factors=None):
    """95% intervals. Calibration factors were computed for 364-day arms and 28-day blocks, so they are
    applied to those only; other rows keep the plain bootstrap and say so."""
    out = []
    for name in control.model.unique():
        c, t = (daily_array(a[a.model == name], group) for a in (control, treatment))
        for block in blocks:
            point, draws = excess(c, t, block)
            for j, e in enumerate(ESTIMANDS):
                f = (factors or {}).get((keys["h"], name, e)) if block == BLOCK else None
                lo, hi = interval(widen(point[j], draws[:, j], f or 1.0))
                out.append({**keys, "model": name, "estimand": e, "block": block, "calibrated": f is not None,
                            "estimate": point[j], "lo95": lo, "hi95": hi})
    return out


def event_rows(control, treatment, group, keys):
    """Point estimates under 28 days; 7-day blocks when a window is shorter than four 28-day blocks."""
    out = []
    for label, (a, b) in EVENT_WINDOWS.items():
        n = b - a + 1
        cut = [p[p.date.between(ARMS[arm] + (a - 1) * DAY, ARMS[arm] + (b - 1) * DAY)]
               for p, arm in ((control, CONTROL), (treatment, TREATMENT))]
        rows = excess_rows(*cut, group, {**keys, "window": label}, blocks=(BLOCK if n >= 4 * BLOCK else 7,))
        out += [{**r, "lo95": np.nan, "hi95": np.nan, "block": 0} if n < 28 else r for r in rows]
    return out


def estimate():
    require_signoff()
    hp, factors = load_tuned(), load_factors()
    touch = load_exposure()["touch_share_2024"]          # secondary exposure; single zones only
    m_rows, e_rows, w_rows, u_rows, s_rows, pseudo, primary = [], [], [], [], [], [], {}
    for rule in RULES:
        wide, group = load_panel(rule, "zone")
        for h in HORIZONS:
            fr, keys = frames(wide, h), {"rule": rule, "h": h}
            arms = {a: predict_arm(fr, wide, first, h, zoo(h, hp), SHORT_DAYS if a == "2025-26" else DAYS)
                    for a, first in ARMS.items()}
            short = {a: p[p.date < ARMS[a] + SHORT_DAYS * DAY] for a, p in arms.items()}
            for a, p in arms.items():
                m_rows += metric_rows(p, group, {**keys, "arm": a, "days": p.date.nunique()})
            e_rows += excess_rows(arms[CONTROL], arms[TREATMENT], group, {**keys, "comparison": "primary"}, factors=factors)
            e_rows += excess_rows(arms["2022-23"], arms[TREATMENT], group,
                                  {**keys, "comparison": "2022-23 control"}, factors=factors)
            e_rows += excess_rows(arms["2022-23"], arms[CONTROL], group,
                                  {**keys, "comparison": "pre-policy pair"}, factors=factors)
            e_rows += excess_rows(short[CONTROL], short["2025-26"], group, {**keys, "comparison": "2025-26, 240 days"})
            e_rows += excess_rows(short[CONTROL], short[TREATMENT], group, {**keys, "comparison": "primary, 240 days"})
            w_rows += event_rows(arms[CONTROL], arms[TREATMENT], group, keys)
            for (model, unit), t in arms[TREATMENT].groupby(["model", "segment"]):
                c = arms[CONTROL][(arms[CONTROL].model == model) & (arms[CONTROL].segment == unit)]
                u_rows.append({**keys, "model": model, "unit": unit, "group": group[unit],
                               "touch_share_2024": touch.get(int(unit[1:])) if unit[1:].isdigit() else np.nan,
                               "excess": metrics(t.y, t.yhat)["WAPE"] - metrics(c.y, c.yhat)["WAPE"]})
            if rule == PRIMARY_RULE and h == PRIMARY_H:
                for name in PRIMARY_MODELS:
                    point, draws = excess(*(daily_array(arms[a][arms[a].model == name], group)
                                            for a in (CONTROL, TREATMENT)))
                    for j, e in enumerate(ESTIMANDS[:2]):
                        primary[f"{e} {name}"] = point[j], widen(point[j], draws[:, j], factors[h, name, e])
                pd.concat([p.assign(arm=a) for a, p in arms.items()]).to_parquet(
                    TABLES / "g4_primary_predictions.parquet", index=False)
            if rule == PRIMARY_RULE:
                for first in pd.date_range("2023-01-08", PRE_POLICY_END - (DAYS - 1) * DAY, freq="28D"):
                    p = predict_arm(fr, wide, first, h, zoo(h, hp))
                    for name, q in p.groupby("model", sort=False):
                        v = contrasts(arm_wape(daily_array(q, group), np.ones((1, DAYS))))[0]
                        pseudo.append({"h": h, "first_target": first.date(), "model": name, "WAPE": v[0],
                                       "inside - outside": v[1], "adjacent - outside": v[2]})
                arms_v2 = [predict_arm(fr, wide, ARMS[a], h, zoo(h, hp, HOLIDAY_V2)) for a in (CONTROL, TREATMENT)]
                s_rows += excess_rows(*arms_v2, group, {**keys, "check": "holiday-v2 features"}, factors=factors)
                w2, g2 = load_panel(rule, "zone", groups="mta")
                f2 = frames(w2, h)
                s_rows += excess_rows(*(predict_arm(f2, w2, ARMS[a], h, zoo(h, hp)) for a in (CONTROL, TREATMENT)),
                                      g2, {**keys, "check": "official MTA zone list"}, factors=factors)
            print(rule, h, "done", flush=True)
    for name, rows in {"g4_metrics": m_rows, "g4_excess": e_rows, "g4_event_windows": w_rows,
                       "g4_unit_excess": u_rows, "g4_sensitivity": s_rows, "g4_pseudo_cutoffs": pseudo}.items():
        pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False)
    table = holm(primary)
    table.to_csv(TABLES / "g4_primary.csv", index=False)
    print(table.round(4).to_string())


if __name__ == "__main__":
    commands = {"tune": tune, "coverage": coverage, "power": power, "estimate": estimate}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()
