"""Gate 4 step 2: transition windows and synthetic forecasting checks.

This CLI only generates synthetic data. Real frozen-arm fitting is available
through g4_transitions.py using the selection saved by g4_tuning.py.
H1/H2 inference is a separate later step.
"""
import argparse
from dataclasses import dataclass
import json
import platform

import numpy as np
import pandas as pd

from data import RESULTS
from evaluate import metrics
from experiments import _clean, _rows
from features import build_features
from models import WeekdayClimatology
from panel import OUTAGES, drop_outages, repair_outages

ARM_STARTS = {2023: "2023-01-08", 2024: "2024-01-07",
              2025: "2025-01-05", 2026: "2026-01-04"}
HORIZONS = (1, 7, 28)
DESCRIPTIVE_END = pd.Timestamp("2026-08-31")
YEAR_DAYS = 364


@dataclass(frozen=True)
class ArmWindow:
    """Inclusive daily ranges; the training span counts calendar days."""
    first_target: pd.Timestamp
    h: int
    target_days: int = YEAR_DAYS

    def __post_init__(self):
        first = pd.Timestamp(self.first_target)
        if pd.isna(first) or first.tz is not None or first != first.normalize() or first.dayofweek != 6:
            raise ValueError("The first target must be a timezone-naive Sunday at midnight")
        if isinstance(self.h, bool) or not isinstance(self.h, (int, np.integer)) or self.h not in HORIZONS:
            raise ValueError("Protocol horizons are 1, 7 and 28 days")
        if (isinstance(self.target_days, bool) or not isinstance(self.target_days, (int, np.integer))
                or not 1 <= self.target_days <= YEAR_DAYS):
            raise ValueError("Target spans must contain 1 to 364 whole days")
        object.__setattr__(self, "first_target", first)

    @property
    def train_end(self):
        return self.first_target - pd.Timedelta(days=self.h)

    @property
    def train_start(self):
        return self.train_end - pd.Timedelta(days=YEAR_DAYS - 1)

    @property
    def target_end(self):
        return self.first_target + pd.Timedelta(days=self.target_days - 1)

    def target_dates(self):
        return pd.date_range(self.first_target, self.target_end)


def protocol_windows(h, matched_descriptive=False):
    """Annual arms plus the short 2026 descriptive arm.

    For a matched descriptive comparison, every arm is truncated to the same
    number of days as January 4-August 31, 2026. Nothing extends into holdout.
    """
    short_days = (DESCRIPTIVE_END - pd.Timestamp(ARM_STARTS[2026])).days + 1
    return {year: ArmWindow(start, h, short_days if matched_descriptive or year == 2026 else YEAR_DAYS)
            for year, start in ARM_STARTS.items()}


def aligned_targets(control, treatment):
    """Match calendar positions, retaining outage positions for alignment."""
    if control.h != treatment.h or control.target_days != treatment.target_days:
        raise ValueError("Matched arms require identical horizons and target spans")
    a, b = control.target_dates(), treatment.target_dates()
    if not np.array_equal(a.dayofweek, b.dayofweek):
        raise ValueError("Matched targets must have the same weekdays")
    return pd.DataFrame({"day": np.arange(1, len(a) + 1), "control_date": a,
                         "treatment_date": b, "weekday": a.dayofweek})


def arm_event_windows(window):
    """Disjoint protocol event windows, cropped to the arm's available span."""
    rows = []
    for first, last in [(1, 7), (8, 28), (29, 90), (91, YEAR_DAYS)]:
        last = min(last, window.target_days)
        if first > last:
            continue
        rows.append({"window": f"days {first}-{last}",
                     "start": window.first_target + pd.Timedelta(days=first - 1),
                     "end": window.first_target + pd.Timedelta(days=last - 1),
                     "days": last - first + 1})
    return pd.DataFrame(rows)


def prepare_arm(wide, window, normalize=False, use_lags=True, log1p=True):
    """Build origin-safe features and enforce complete eligible fit/score rows.

    Outages are repaired before feature construction and removed as labels.
    Warm-up history must precede the 364-day training span; cleaning may not
    silently shorten that span or drop a target/unit. Accepts in-memory panels
    only, so this helper neither opens data files nor selects spatial units.
    """
    if (wide.empty or not isinstance(wide.index, pd.DatetimeIndex) or wide.index.tz is not None
            or not wide.index.is_unique or not wide.index.is_monotonic_increasing
            or not wide.index.equals(wide.index.normalize()) or not wide.columns.is_unique):
        raise ValueError("Panel requires unique ordered daily dates and unique units")
    if len(wide.columns) == 0 or any(not isinstance(unit, str) or not unit for unit in wide.columns):
        raise ValueError("Panel unit names must be nonempty strings")
    # Discard later observations before constructing any features.
    panel = wide.loc[:window.target_end]
    if panel.empty:
        raise ValueError("Panel must include the arm's training and target dates")
    expected = pd.date_range(panel.index.min(), window.target_end)
    if not panel.index.as_unit("ns").equals(expected):
        raise ValueError("Panel must contain consecutive days through the target end")
    counts = panel.to_numpy(float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (not log1p and (counts <= 0).any()):
        raise ValueError("Panel counts must be finite and nonnegative; plain log requires positive counts")
    frame = build_features(repair_outages(panel), window.h, use_lags=use_lags,
                           normalize=normalize, log1p=log1p)
    train = _clean(drop_outages(_rows(frame, window.train_start, window.train_end)))
    test = _clean(drop_outages(_rows(frame, window.first_target, window.target_end)))
    for name, part, start, end in [("training", train, window.train_start, window.train_end),
                                    ("target", test, window.first_target, window.target_end)]:
        dates = pd.date_range(start, end).difference(OUTAGES)
        keys = pd.MultiIndex.from_product([dates, panel.columns], names=["date", "segment"])
        observed = pd.MultiIndex.from_frame(part[["date", "segment"]])
        if len(observed) != len(keys) or not keys.difference(observed).empty:
            raise ValueError(f"Incomplete {name} rows: provide all units and sufficient warm-up history")
    return train, test


def fit_arm(wide, window, model, use_lags=True, log1p=True):
    """Fit one supplied model once and predict the full eligible arm."""
    train, test = prepare_arm(wide, window, normalize=getattr(model, "normalize", False),
                              use_lags=use_lags, log1p=log1p)
    model.fit(train)
    observed = repair_outages(wide.loc[:window.target_end])
    yhat = np.asarray(model.predict(test, observed), dtype=float)
    if yhat.shape != (len(test),) or not np.isfinite(yhat).all() or (yhat < 0).any():
        raise ValueError("Model must return one finite nonnegative prediction per target/unit")
    return test[["date", "segment", "y"]].assign(yhat=yhat, h=window.h, model=model.name)


def _synthetic_panel(window, inside_shift=0.0):
    dates = pd.date_range(window.train_start - pd.Timedelta(days=84), window.target_end)
    weekday = dates.dayofweek.to_numpy() + 1
    panel = pd.DataFrame({"toy_inside": 100.0 * weekday, "toy_adjacent": 200.0 * weekday,
                          "toy_outside": 300.0 * weekday}, index=dates)
    panel.loc[window.first_target:, "toy_inside"] *= 1 + inside_shift
    return panel


def synthetic_checks():
    """Deterministic null and injected-shift checks; no real panel access."""
    rows = []
    for h in HORIZONS:
        windows = protocol_windows(h)
        control = windows[2024]
        treatment = windows[2025]
        aligned_targets(control, treatment)
        baseline = fit_arm(_synthetic_panel(control), control, WeekdayClimatology())
        for scenario, shift in [("no shift", 0.0), ("inside demand +25%", 0.25)]:
            candidate = fit_arm(_synthetic_panel(treatment, shift), treatment, WeekdayClimatology())
            def difference(unit=None):
                a, b = baseline, candidate
                if unit is not None:
                    a, b = a[a.segment == unit], b[b.segment == unit]
                ma, mb = metrics(a.y, a.yhat), metrics(b.y, b.yhat)
                return np.array([mb["WAPE"] - ma["WAPE"], mb["Bias"] - ma["Bias"]])
            pooled = difference()
            exposure = difference("toy_inside") - difference("toy_outside")
            # Inside contributes 100 of 600 unshifted trips per weekday factor.
            expected_pooled = shift / (6 + shift)
            expected_exposure = shift / (1 + shift)
            measured = np.r_[pooled, exposure]
            expected = [expected_pooled, -expected_pooled, expected_exposure, -expected_exposure]
            passed = bool(np.allclose(measured, expected, rtol=1e-12, atol=1e-12))
            if not passed:
                raise AssertionError("Synthetic transition contrast did not recover its known shift")
            rows.append({"scenario": scenario, "h": h, "target_days": control.target_days,
                         "synthetic_H1_WAPE": pooled[0], "synthetic_H1_Bias": pooled[1],
                         "synthetic_H2_WAPE": exposure[0], "synthetic_H2_Bias": exposure[1],
                         "expected_H1_WAPE": expected_pooled, "expected_H2_WAPE": expected_exposure,
                         "passed": passed})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-check", action="store_true", required=True,
                        help="validate toy data only; no real-data mode is implemented")
    parser.parse_args()
    checks = synthetic_checks()
    plans = []
    for h in HORIZONS:
        for matched in (False, True):
            for year, window in protocol_windows(h, matched).items():
                plans.append({"arm_year": year, "h": h, "matched_descriptive": matched,
                              "train_start": window.train_start, "train_end": window.train_end,
                              "train_calendar_days": YEAR_DAYS, "target_start": window.first_target,
                              "target_end": window.target_end, "target_days": window.target_days})
    root = RESULTS / "tables"
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(plans).to_csv(root / "g4_transition_windows.csv", index=False)
    checks.to_csv(root / "g4_transition_synthetic_checks.csv", index=False)
    with open(root / "g4_transition_synthetic_metadata.json", "w") as handle:
        json.dump({"scope": "synthetic checks only; no real H1/H2 estimates",
                   "generator": "three toy units with a deterministic weekly pattern",
                   "forecast_model": "frozen training-weekday mean",
                   "inside_demand_shift": 0.25, "horizons": list(HORIZONS),
                   "signoff_required_for_real_study": True,
                   "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                   "pandas": pd.__version__}}, handle, indent=2)
        handle.write("\n")
    print(checks.to_string(index=False))


if __name__ == "__main__":
    main()
