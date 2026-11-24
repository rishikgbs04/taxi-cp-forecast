"""Feature engineering for direct h-step-ahead daily demand forecasting.

For a target date t and horizon h, only observations up to t-h are used.
All demand features are in log space. With `normalize=True` every lag is expressed
relative to the reference level  ref_t = mean(log y[t-h-6 .. t-h])  (the most recent
observed week), and the target becomes log y_t - ref_t. That makes the model
scale-free: a level shift moves ref, not the learned mapping.

With `robust=True` (added after the E5 error analysis) the lags are taken from a
cleaned series in which days that deviate more than ANOMALY_THRESH (in log space)
from the median of the same weekday over the previous four weeks are replaced by that
median, and the reference level uses a 7-day median. This is causal: each day is
cleaned using only earlier days. The target is never cleaned.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from data import POLICY_START

_HOL = USFederalHolidayCalendar().holidays("2021-01-01", "2027-12-31")
_EXTRA = pd.to_datetime([f"{y}-12-24" for y in range(2021, 2028)] + [f"{y}-12-31" for y in range(2021, 2028)])
HOLIDAYS = _HOL.union(_EXTRA)
ANOMALY_THRESH = 0.35   # |log deviation| ~ a 30% drop / 42% jump vs. the same-weekday norm


def _long_weekends(years=range(2021, 2028)) -> pd.DatetimeIndex:
    """Fri-Mon around Monday federal holidays, Fri-Sun around Friday ones, and Wed-Sun of Thanksgiving."""
    days = []
    for h in _HOL:
        if h.day_of_week == 0:
            days += list(pd.date_range(h - pd.Timedelta(days=3), h))
        elif h.day_of_week == 4:
            days += list(pd.date_range(h, h + pd.Timedelta(days=2)))
    return pd.DatetimeIndex(days)


def _thanksgiving(years=range(2021, 2028)) -> pd.DatetimeIndex:
    days = []
    for y in years:
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        th = nov[nov.day_of_week == 3][3]
        days += list(pd.date_range(th - pd.Timedelta(days=1), th + pd.Timedelta(days=3)))
    return pd.DatetimeIndex(days)


LONG_WEEKENDS, THANKSGIVING = _long_weekends(), _thanksgiving()
HOLIDAY_V2 = ["long_weekend", "thanksgiving"]   # opt-in extra features (E6)
ANOMALY_FEATURES = ["origin_anomaly", "reference_anomaly_fraction",
                    "reference_log_deviation", "lag28_anomaly_fraction"]


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    f = pd.DataFrame(index=dates)
    f["dow"] = dates.day_of_week
    f["is_weekend"] = (f["dow"] >= 5).astype(int)
    f["month"] = dates.month
    doy = dates.day_of_year
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["holiday"] = dates.isin(HOLIDAYS).astype(int)
    f["pre_holiday"] = (dates + pd.Timedelta(days=1)).isin(HOLIDAYS).astype(int)
    f["post_holiday"] = (dates - pd.Timedelta(days=1)).isin(HOLIDAYS).astype(int)
    md = dates.month * 100 + dates.day
    f["xmas_window"] = ((md >= 1220) | (md <= 102)).astype(int)
    f["long_weekend"] = dates.isin(LONG_WEEKENDS).astype(int)
    f["thanksgiving"] = dates.isin(THANKSGIVING).astype(int)
    f["post_policy"] = (dates >= POLICY_START).astype(int)
    return f


def lag_spec(h: int):
    recent = list(range(h, h + 7))                                # last observed week
    weekly = [7 * m for m in range(1, 9) if 7 * m >= h][:4]       # same weekday, 4 weeks
    return recent, weekly


def clean_anomalies(ly: pd.Series, thresh: float = ANOMALY_THRESH):
    """Replace anomalous days in a log series by the trailing same-weekday median (causal).
    Returns (cleaned series, boolean anomaly mask)."""
    norm = pd.concat([ly.shift(7 * k) for k in range(1, 5)], axis=1).median(axis=1)
    anom = (ly - norm).abs() > thresh
    return ly.where(~anom | norm.isna(), norm), anom & norm.notna()


def build_features(wide: pd.DataFrame, h: int, use_lags: bool = True, normalize: bool = False,
                   robust: bool = False, anomaly_flags: bool = False, log1p: bool = False) -> pd.DataFrame:
    """Long frame with target/reference and optional origin-safe anomaly descriptors.

    One unit per column of `wide` (the three segments, or zones). log1p=True models
    log(y + 1), for units that can have zero-trip days; models undo it via `log_shift`.

    anomaly_flags preserves all existing lags, targets and reference values.
    """
    cal = calendar_features(wide.index)
    out = []
    for seg in wide.columns:
        ly = np.log1p(wide[seg]) if log1p else np.log(wide[seg])
        lx = clean_anomalies(ly)[0] if robust else ly          # series the lags are read from
        f = cal.copy()
        f["segment"] = seg
        f["y"] = wide[seg]
        ref = lx.shift(h).rolling(7).median() if robust else lx.shift(h).rolling(7).mean()
        f["ref"] = ref
        if anomaly_flags:
            # Flags describe observed inputs; no raw value or normalization reference is replaced.
            norm = pd.concat([ly.shift(7 * k) for k in range(1, 5)], axis=1).median(axis=1)
            _, anomaly = clean_anomalies(ly)
            observed = anomaly.astype(float).shift(h)
            f["origin_anomaly"] = observed
            f["reference_anomaly_fraction"] = observed.rolling(7).mean()
            f["reference_log_deviation"] = (ly - norm).shift(h).rolling(7).mean()
            f["lag28_anomaly_fraction"] = observed.rolling(28).mean()
        if use_lags:
            recent, weekly = lag_spec(h)
            for k in sorted(set(recent + weekly)):
                f[f"lag_{k}"] = lx.shift(k) - (ref if normalize else 0)
            f["roll28"] = lx.shift(h).rolling(28).mean() - (ref if normalize else 0)
        f["target"] = ly - (ref if normalize else 0)
        out.append(f)
    df = pd.concat(out).rename_axis("date").reset_index()
    if log1p:
        df["log_shift"] = 1.0
    flags = pd.DataFrame({f"seg_{s}": (df["segment"] == s).astype(int) for s in wide.columns})
    return pd.concat([df, flags], axis=1)


def unit_names(df: pd.DataFrame) -> list[str]:
    return [c[len("seg_"):] for c in df.columns if c.startswith("seg_")]


def feature_columns(df: pd.DataFrame, one_hot: bool, policy: bool = False, extra=()):
    base = (["post_policy"] if policy else []) + ["is_weekend", "doy_sin", "doy_cos", "holiday", "pre_holiday",
                                                  "post_holiday", "xmas_window"] + list(extra)
    lags = [c for c in df.columns if c.startswith("lag_") or c == "roll28"]
    segs = [f"seg_{s}" for s in unit_names(df)]
    if one_hot:
        return base + lags + segs, ["dow", "month"]           # categorical cols one-hot encoded later
    return base + lags + segs + ["dow", "month"], []


def design_matrix(df, one_hot: bool, policy: bool = False, extra=(), drop=()):
    cols, cats = feature_columns(df, one_hot, policy, extra)
    X = df[cols].copy()
    for c in cats:
        X = X.join(pd.get_dummies(df[c].astype(int), prefix=c, dtype=float).reindex(
            columns=[f"{c}_{v}" for v in (range(7) if c == "dow" else range(1, 13))], fill_value=0.0))
    # weekday x segment interaction (segments have different weekly shapes)
    if one_hot:
        X = pd.concat([X, pd.DataFrame({
            f"dow{d}_x_{s}": ((df["dow"] == d) & (df["segment"] == s)).astype(float)
            for s in unit_names(df) for d in range(7)}, index=df.index)], axis=1)
    if drop:
        X = X[[c for c in X.columns if not any(in_group(c, g, X.columns) for g in drop)]]
    return X


# ---- Feature groups for ablations (E4) ------------------------------------------
FEATURE_GROUPS = ["recent_lags", "weekly_lags", "roll28", "holidays", "seasonality", "weekday", "segment"]


def in_group(col: str, group: str, all_cols) -> bool:
    """Does design-matrix column `col` belong to ablation group `group`?
    The horizon is recovered from the smallest lag present (lags start at h)."""
    lag_ks = [int(c[4:]) for c in all_cols if c.startswith("lag_")]
    if col.startswith("lag_") and group in ("recent_lags", "weekly_lags"):
        recent, weekly = lag_spec(min(lag_ks))
        k = int(col[4:])
        return (k in weekly) if group == "weekly_lags" else (k in recent and k not in weekly)
    if group == "roll28":
        return col == "roll28"
    if group == "holidays":
        return col in ("holiday", "pre_holiday", "post_holiday", "xmas_window", *HOLIDAY_V2)
    if group == "seasonality":
        return col in ("doy_sin", "doy_cos", "month") or col.startswith("month_")
    if group == "weekday":
        return col in ("dow", "is_weekend") or col.startswith("dow")
    if group == "segment":
        return col.startswith("seg_") or "_x_" in col
    return False
