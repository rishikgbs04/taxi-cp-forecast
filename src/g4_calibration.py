"""Gate 4 interval calibration on the zone panel, applied to the saved Gate 4 results.

    python src/g4_calibration.py coverage   interval coverage on simulated no-change years, and calibration factors
    python src/g4_calibration.py power      chance of "supported" when a known shift is added
    python src/g4_calibration.py apply      calibrated intervals for the saved Gate 4 contrasts, and interpretation tables

`coverage` and `power` use pre-policy targets only (to 2024-12-28). Their factors were fixed on 2026-11-24, before any
H1 or H2 estimate existed. `apply` reads the forecasts written by g4_transitions.py and reproduces the bootstrap draws
of g4_complete.py exactly, then widens them; it fits nothing.
"""
import json
import sys

import numpy as np
import pandas as pd

from data import RESULTS
from evaluate import _block_idx
from experiments import _clean, _rows
from features import build_features
from ingest_tlc import RULES
from models import LGBMModel, RidgeModel, SeasonalNaive, WeekdayClimatology
from panel import GROUPS, OUTAGES, drop_outages, load_panel

TABLES = RESULTS / "tables"
DAY = pd.Timedelta(days=1)
HORIZONS, DAYS = [1, 7, 28], 364
ARMS = {"2022-23": pd.Timestamp("2023-01-08"), "2023-24": pd.Timestamp("2024-01-07"),
        "2024-25": pd.Timestamp("2025-01-05"), "2025-26": pd.Timestamp("2026-01-04")}
CONTROL, TREATMENT = "2023-24", "2024-25"
SHORT_DAYS = 240                                  # 2026-01-04 .. 2026-08-31
PRE_POLICY_END = pd.Timestamp("2024-12-28")       # before the fare-recording change
# The simulated Holm decisions in g4_power.csv / g4_coverage.csv test LightGBM alone (two cells). The analysis that
# was run (g4_complete.py) used four cells; `apply` follows it.
PRIMARY_RULE, PRIMARY_H, PRIMARY_MODELS = "inclusive", 1, ["LightGBM"]
SIMULATED_MODELS = ["Weekday mean", "LightGBM"]   # coverage is also shown for the level reference
BLOCK, N_BOOT, MARGIN, ALPHA = 28, 2000, 0.02, 0.05
HPARAMS = TABLES / "g4_selected_hparams.json"           # written by g4_tuning.py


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
    hp = json.loads(HPARAMS.read_text())
    return {k: hp[k] for k in ("ridge_alpha", "lgbm_leaves", "lgbm_trees")}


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


# ---------------------------------------------------------------- calibrating the saved Gate 4 results
COMPARISONS = {"main": (2024, 2025), "historical_sensitivity": (2023, 2024)}
WAPE_METRICS = {"H1_WAPE": "H1", "H2_WAPE": "H2"}
RUN_PRIMARY = ("Weekday mean", "LightGBM")        # the four cells g4_complete.py adjusted together
SEED = 20261124


def recalibrate(components, factors, seed=SEED):
    """Calibrated intervals for every saved 364-day contrast, and the four-cell Holm family as it was run.

    components: (rule, h, model, year) -> daily arrays from g4_complete.load_components.
    factors: (h, model, "H1" | "H2") -> widening factor from g4_calibration.csv.
    Draws use g4_complete's seeds, so factor 1 returns its intervals exactly."""
    from g4_complete import seed_for
    from g4_inference import METRICS, contrast, decision, holm_intervals
    rows, primary = [], {}
    rules = sorted({k[0] for k in components}, key=RULES.index)
    models = list(dict.fromkeys(k[2] for k in components))
    for rule in rules:
        for h in HORIZONS:
            for model in models:
                for comparison, (a, b) in COMPARISONS.items():
                    identity = {"comparison": comparison, "rule": rule, "h": h, "model": model,
                                "control_year": a, "treatment_year": b}
                    point, bounds, draws = contrast(components[rule, h, model, a], components[rule, h, model, b],
                                                    BLOCK, N_BOOT, seed_for(seed, *identity.values(), "all", BLOCK))
                    for metric, est in WAPE_METRICS.items():
                        j = METRICS.index(metric)
                        f = factors[h, model, est]
                        wide = widen(point[j], draws[:, j], f)
                        lo, hi = interval(wide)
                        rows.append({**identity, "metric": metric, "estimate": point[j],
                                     "lo_plain": bounds[0, j], "hi_plain": bounds[1, j], "factor": f,
                                     "lo_calibrated": lo, "hi_calibrated": hi,
                                     "decision_plain": decision(bounds[0, j], bounds[1, j]),
                                     "decision_calibrated": decision(lo, hi)})
                        if comparison == "main" and rule == PRIMARY_RULE and h == PRIMARY_H and model in RUN_PRIMARY:
                            primary[model, metric] = point[j], wide
    order = [(m, metric) for m in RUN_PRIMARY for metric in WAPE_METRICS]
    adjusted = holm_intervals(np.column_stack([primary[k][1] for k in order]))
    table = pd.DataFrame([{"model": m, "metric": metric, "estimate": primary[m, metric][0],
                           **{k: v[i] for k, v in adjusted.items()},
                           "decision": decision(adjusted["adjusted_lo"][i], adjusted["adjusted_hi"][i],
                                                adjusted["lo_open"][i], adjusted["hi_open"][i])}
                          for i, (m, metric) in enumerate(order)])
    return pd.DataFrame(rows), table


def interpretation(contrasts, pseudo):
    """H1 and H2 next to the yearly transitions without a toll, from the saved tables (h = 1, 28-day blocks)."""
    keep = lambda t: t[(t.h == PRIMARY_H) & (t.block_days == BLOCK) & (t.window == "all")
                       & t.metric.isin(list(WAPE_METRICS)) & t.model.isin(RUN_PRIMARY)]
    c = keep(contrasts)
    p = keep(pseudo).assign(comparison=lambda t: "pseudo " + t.cutoff.astype(str))
    both = pd.concat([c, p], ignore_index=True)
    names = {"main": "2024 to 2025 (H)", "historical_sensitivity": "2023 to 2024", "pseudo 2023-12-24": "pseudo 2023-12-24",
             "pseudo 2023-12-31": "pseudo 2023-12-31", "post_policy_descriptive": "2025 to 2026, 240 days"}
    both = both[both.comparison.isin(names)].assign(comparison=lambda t: t.comparison.map(names))
    out = both.pivot_table(index=["metric", "model", "rule"], columns="comparison", values="estimate")
    out = out.reindex(columns=list(names.values()))
    return out.reindex(RULES, level="rule").reset_index()


def apply():
    from g4_complete import load_components
    from g4_transitions import load_selection
    components = load_components(load_selection())
    factors = load_factors()
    # Check first that the draws are g4_complete's: with factor 1 everything must match the saved tables.
    plain_rows, plain_primary = recalibrate(components, {k: 1.0 for k in factors})
    saved = pd.read_csv(TABLES / "g4_contrasts.csv")
    saved = saved[(saved.window == "all") & (saved.block_days == BLOCK) & saved.comparison.isin(list(COMPARISONS))]
    keys = ["comparison", "rule", "h", "model", "metric"]
    m = plain_rows.merge(saved, on=keys, how="left")
    if m.lo.isna().any() or not np.allclose(m[["estimate_x", "lo_plain", "hi_plain"]].to_numpy(),
                                            m[["estimate_y", "lo", "hi"]].to_numpy(), rtol=0, atol=1e-12):
        raise ValueError("Saved contrasts are not reproduced; do not apply factors to different draws")
    ran = pd.read_csv(TABLES / "g4_primary_decisions.csv").query("block_days == @BLOCK")
    ran = ran.set_index(["model", "metric"]).loc[[tuple(k) for k in plain_primary[["model", "metric"]].to_numpy()]]
    if list(ran.decision) != list(plain_primary.decision):
        raise ValueError("Saved primary decisions are not reproduced")
    rows, primary = recalibrate(components, factors)
    rows.to_csv(TABLES / "g4_calibrated_contrasts.csv", index=False)
    primary.assign(decision_as_run=list(ran.decision)).to_csv(TABLES / "g4_calibrated_primary.csv", index=False)
    table = interpretation(pd.read_csv(TABLES / "g4_contrasts.csv"), pd.read_csv(TABLES / "g4_pseudo_cutoffs.csv"))
    table.to_csv(TABLES / "g4_interpretation.csv", index=False)
    pd.set_option("display.width", 200)
    print(primary.assign(decision_as_run=list(ran.decision)).round(4).to_string())
    print((table.set_index(["metric", "model", "rule"]) * 100).round(2).to_string())


if __name__ == "__main__":
    commands = {"coverage": coverage, "power": power, "apply": apply}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()
