"""Feature engineering for direct h-step-ahead daily demand forecasting.

For a target date t and horizon h, only observations up to t-h are used.
All demand features are in log space. With `normalize=True` every lag is expressed
relative to the reference level  ref_t = mean(log y[t-h-6 .. t-h])  (the most recent
observed week), and the target becomes log y_t - ref_t. That makes the model
scale-free: a level shift moves ref, not the learned mapping.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from data import SEGMENTS, POLICY_START

_HOL = USFederalHolidayCalendar().holidays("2023-01-01", "2027-12-31")
_EXTRA = pd.to_datetime([f"{y}-12-24" for y in range(2023, 2028)] + [f"{y}-12-31" for y in range(2023, 2028)])
HOLIDAYS = _HOL.union(_EXTRA)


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
    f["post_policy"] = (dates >= POLICY_START).astype(int)
    return f


def lag_spec(h: int):
    recent = list(range(h, h + 7))                                # last observed week
    weekly = [7 * m for m in range(1, 9) if 7 * m >= h][:4]       # same weekday, 4 weeks
    return recent, weekly


def build_features(wide: pd.DataFrame, h: int, use_lags: bool = True, normalize: bool = False) -> pd.DataFrame:
    """Long frame with columns: date, segment, y, target, ref, + features."""
    cal = calendar_features(wide.index)
    out = []
    for seg in SEGMENTS:
        ly = np.log(wide[seg])
        f = cal.copy()
        f["segment"] = seg
        f["y"] = wide[seg]
        ref = ly.shift(h).rolling(7).mean()
        f["ref"] = ref
        if use_lags:
            recent, weekly = lag_spec(h)
            for k in sorted(set(recent + weekly)):
                f[f"lag_{k}"] = ly.shift(k) - (ref if normalize else 0)
            f["roll28"] = ly.shift(h).rolling(28).mean() - (ref if normalize else 0)
        f["target"] = ly - (ref if normalize else 0)
        out.append(f)
    df = pd.concat(out).rename_axis("date").reset_index()
    for s in SEGMENTS:
        df[f"seg_{s}"] = (df["segment"] == s).astype(int)
    return df


def feature_columns(df: pd.DataFrame, one_hot: bool, policy: bool = False):
    base = (["post_policy"] if policy else []) + ["is_weekend", "doy_sin", "doy_cos", "holiday", "pre_holiday", "post_holiday", "xmas_window"]
    lags = [c for c in df.columns if c.startswith("lag_") or c == "roll28"]
    segs = [f"seg_{s}" for s in SEGMENTS]
    if one_hot:
        return base + lags + segs, ["dow", "month"]           # categorical cols one-hot encoded later
    return base + lags + segs + ["dow", "month"], []


def design_matrix(df, one_hot: bool, policy: bool = False):
    cols, cats = feature_columns(df, one_hot, policy)
    X = df[cols].copy()
    for c in cats:
        X = X.join(pd.get_dummies(df[c].astype(int), prefix=c, dtype=float).reindex(
            columns=[f"{c}_{v}" for v in (range(7) if c == "dow" else range(1, 13))], fill_value=0.0))
    # weekday x segment interaction (segments have different weekly shapes)
    if one_hot:
        for s in SEGMENTS:
            for d in range(7):
                X[f"dow{d}_x_{s}"] = ((df["dow"] == d) & (df["segment"] == s)).astype(float)
    return X
