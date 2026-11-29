"""Gate 6, E4: do drift detectors flag the change at go-live, and how often do they raise false alarms?

    python src/g6_drift.py

Four detectors, each run on every yearly arm (first target 2023-01-08, 2024-01-07, 2025-01-05, 2026-01-04):
  Page-Hinkley, ADWIN   error drift: daily pooled log(forecast / actual) of the arm's frozen LightGBM (saved Gate 4
                        forecasts, horizons 1, 7, 28)
  KS                    demand-level drift: last 14 days of weekday-adjusted log total trips against the arm's
                        training year
  MMD                   spatial drift: last 14 days of zone trip shares (60 units) against the training year

Thresholds are set on the 2023 arm only: the most sensitive setting that raises no alarm there. The 2024 arm then
gives false alarms in an ordinary year, and the 2025 arm the delay after go-live. 2023 itself drifted a lot (a model
trained on 2022 forecasting the recovery year), so these thresholds are loose. As a check added after seeing that,
thresholds are also set on the 2024 arm; then 2024 false alarms are zero by construction and only the delay is new. Alarms on 2024-12-29 to 2025-01-04
are counted apart, because trip recording changed then. Runs for the inclusive and nonflex rules: if an alarm
disappears without Flex Fare trips, it is about Flex Fare, not the toll.
"""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import ks_2samp

from data import POLICY_START, RESULTS
from panel import OUTAGES, load_panel

TABLES = RESULTS / "tables"
DAY = pd.Timedelta(days=1)
ARMS = {2023: pd.Timestamp("2023-01-08"), 2024: pd.Timestamp("2024-01-07"),
        2025: pd.Timestamp("2025-01-05"), 2026: pd.Timestamp("2026-01-04")}
LAST_DAY = pd.Timestamp("2026-08-31")
CALIBRATION_ARM, ORDINARY_ARM, POLICY_ARM = 2023, 2024, 2025
RECORDING_CHANGE = (pd.Timestamp("2024-12-29"), pd.Timestamp("2025-01-04"))
RULES = ("inclusive", "nonflex")
HORIZONS = (1, 7, 28)
WINDOW = 14                    # days in each KS / MMD test window
PH_DELTA = 0.005               # Page-Hinkley tolerance: 0.5% in log error
ADWIN_DELTAS = (0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
ADWIN_MIN = 7                  # smallest sub-window ADWIN compares (one week)


def arm_end(year):
    return min(ARMS[year] + 363 * DAY, LAST_DAY)


# ---------------------------------------------------------------- detectors
def page_hinkley(x, delta=PH_DELTA, lam=np.inf):
    """Two-sided Page-Hinkley. Returns (alarm indices, largest excursion before any alarm).

    The running mean starts again after each alarm, as do the cumulative sums."""
    alarms, peak = [], 0.0
    n = mean = up = low = up_min = low_max = 0.0
    for i, v in enumerate(x):
        n += 1
        mean += (v - mean) / n
        up += v - mean - delta
        low += v - mean + delta
        up_min, low_max = min(up_min, up), max(low_max, low)
        excursion = max(up - up_min, low_max - low)
        if not alarms:
            peak = max(peak, excursion)
        if excursion > lam:
            alarms.append(i)
            n = mean = up = low = up_min = low_max = 0.0
    return alarms, peak


def adwin(x, delta, value_range, min_size=ADWIN_MIN):
    """ADWIN with the Hoeffding bound: drop the older part of the window when two parts differ in mean.

    Returns the indices at which the window was cut (alarms)."""
    alarms, start = [], 0
    x = np.asarray(x, float)
    for i in range(len(x)):
        while i + 1 - start >= 2 * min_size:
            w = x[start:i + 1]
            n, cs = len(w), np.cumsum(w)
            k = np.arange(min_size, n - min_size + 1)
            mu0, mu1 = cs[k - 1] / k, (cs[-1] - cs[k - 1]) / (n - k)
            m = 1 / (1 / k + 1 / (n - k))
            eps = value_range * np.sqrt(np.log(4 * n / delta) / (2 * m))
            hit = np.flatnonzero(np.abs(mu0 - mu1) > eps)
            if not len(hit):
                break
            start += int(k[hit[-1]])                     # keep only the part after the latest change
            if not alarms or alarms[-1] != i:
                alarms.append(i)
    return alarms


def ks_stat(reference, window):
    return ks_2samp(reference, window).statistic


def rbf(a, b, bandwidth):
    return np.exp(-((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) / (2 * bandwidth ** 2))


def mmd2(reference, window, bandwidth, ref_term=None):
    """Unbiased squared MMD with an RBF kernel. ref_term (the reference-only part) can be passed in, as it is the
    same for every window."""
    n, m = len(reference), len(window)
    if ref_term is None:
        kxx = rbf(reference, reference, bandwidth)
        ref_term = (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
    kyy = rbf(window, window, bandwidth)
    return ref_term + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * rbf(reference, window, bandwidth).mean()


def median_bandwidth(reference):
    d = np.sqrt(((reference[:, None, :] - reference[None, :, :]) ** 2).sum(-1))
    return float(np.median(d[np.triu_indices(len(reference), 1)]))


# ---------------------------------------------------------------- streams
def error_stream(pred):
    """Daily pooled log(forecast / actual) from one frozen arm's forecasts."""
    g = pred.groupby("date")[["y", "yhat"]].sum().sort_index()
    return pd.Series(np.log(g.yhat / g.y).to_numpy(), index=pd.DatetimeIndex(g.index))


def input_streams(wide, year):
    """Reference (training year) and arm-day inputs: weekday-adjusted log total, and zone shares."""
    first = ARMS[year]
    ref_days = pd.date_range(first - 364 * DAY, first - DAY).difference(OUTAGES)
    arm_days = pd.date_range(first, arm_end(year)).difference(OUTAGES)
    total = np.log(wide.sum(axis=1))
    weekday = total[ref_days].groupby(ref_days.dayofweek).mean()
    level = total - weekday.reindex(total.index.dayofweek).to_numpy()
    shares = wide.div(wide.sum(axis=1), axis=0)
    return {"ref_days": ref_days, "ref_level": level[ref_days].to_numpy(), "level": level[arm_days],
            "ref_shares": shares.loc[ref_days].to_numpy(), "shares": shares.loc[arm_days]}


def window_stats(streams):
    """KS and MMD for each arm day with a full 14-day window inside the arm. Index: the window's last day."""
    level, shares = streams["level"], streams["shares"]
    ref = streams["ref_shares"]
    bandwidth = median_bandwidth(ref)
    kxx = rbf(ref, ref, bandwidth)
    ref_term = (kxx.sum() - np.trace(kxx)) / (len(ref) * (len(ref) - 1))
    rows = []
    for end in range(WINDOW - 1, len(level)):
        days = slice(end - WINDOW + 1, end + 1)
        rows.append({"date": level.index[end],
                     "ks": ks_stat(streams["ref_level"], level.iloc[days].to_numpy()),
                     "mmd": mmd2(ref, shares.iloc[days].to_numpy(), bandwidth, ref_term)})
    return pd.DataFrame(rows).set_index("date")


# ---------------------------------------------------------------- calibration and evaluation
def calibrate(errors, stats):
    """Most sensitive settings with no alarm in the calibration arm. errors: Series; stats: DataFrame (ks, mmd)."""
    x = errors.to_numpy()
    value_range = float(x.max() - x.min())
    quiet = [d for d in ADWIN_DELTAS if not adwin(x, d, value_range)]
    return {"ph_lambda": page_hinkley(x)[1] * 1.0001, "adwin_delta": max(quiet) if quiet else min(ADWIN_DELTAS),
            "adwin_range": value_range, "ks": float(stats.ks.max()) * 1.0001, "mmd": float(stats.mmd.max()) * 1.0001}


def alarms(errors, stats, cal):
    """Alarm dates per detector. KS and MMD alarms are first days of each run of days above threshold."""
    x = errors.to_numpy()
    out = {"Page-Hinkley": list(errors.index[page_hinkley(x, PH_DELTA, cal["ph_lambda"])[0]]),
           "ADWIN": list(errors.index[adwin(x, cal["adwin_delta"], cal["adwin_range"])])}
    for name, col in (("KS", "ks"), ("MMD", "mmd")):
        above = stats[col] > cal[col]
        starts = above & ~above.shift(1, fill_value=False)
        out[name] = list(stats.index[starts.to_numpy()])
    return out


def summarize(found, year):
    """One row per detector: alarm count, first alarm, delay after go-live."""
    rows = []
    for detector, dates in found.items():
        dates = pd.DatetimeIndex(dates)
        recording = dates[(dates >= RECORDING_CHANGE[0]) & (dates <= RECORDING_CHANGE[1])]
        first = dates.min() if len(dates) else pd.NaT
        rows.append({"detector": detector, "arm_year": year, "alarms": len(dates) - len(recording),
                     "alarms_recording_change_week": len(recording), "first_alarm": first,
                     "delay_days": (first - POLICY_START).days if year == POLICY_ARM and len(dates) else np.nan,
                     "alarm_dates": ";".join(str(d.date()) for d in dates)})
    return rows


def load_errors(rule, h):
    pred = pq.read_table(TABLES / "g4_transition_predictions.parquet",
                         filters=[("rule", "=", rule), ("h", "=", h), ("model", "=", "LightGBM")],
                         columns=["date", "segment", "y", "yhat", "arm_year"]).to_pandas()
    return {int(y): error_stream(p) for y, p in pred.groupby("arm_year")}


def main():
    summary, thresholds, series = [], {}, []
    for rule in RULES:
        wide, _ = load_panel(rule, "zone")
        stats = {}
        for year in ARMS:
            stats[year] = window_stats(input_streams(wide, year))
            series.append(stats[year].reset_index().assign(rule=rule, arm_year=year))
        for h in HORIZONS:
            errors = load_errors(rule, h)
            for cal_arm in (CALIBRATION_ARM, ORDINARY_ARM):
                cal = calibrate(errors[cal_arm], stats[cal_arm])
                thresholds[f"{rule}, h={h}" + ("" if cal_arm == CALIBRATION_ARM else ", calibrated on 2024")] = cal
                for year in ARMS:
                    if cal_arm == ORDINARY_ARM and year < POLICY_ARM:
                        continue
                    for row in summarize(alarms(errors[year], stats[year], cal), year):
                        # KS and MMD do not depend on the horizon; keep them once, under h = 1.
                        if row["detector"] in ("KS", "MMD") and h != 1:
                            continue
                        summary.append({"rule": rule, "h": h if row["detector"] not in ("KS", "MMD") else "all",
                                        "calibrated_on": cal_arm, **row})
            print(f"drift done: {rule}, h={h}", flush=True)
    out = pd.DataFrame(summary)
    out.to_csv(TABLES / "g6_drift_alarms.csv", index=False)
    pd.concat(series, ignore_index=True).to_csv(TABLES / "g6_drift_window_stats.csv", index=False)
    (TABLES / "g6_drift_thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")
    pd.set_option("display.width", 200)
    print(out.drop(columns="alarm_dates").to_string(index=False))


def load_thresholds():
    return json.loads((TABLES / "g6_drift_thresholds.json").read_text())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    main()
