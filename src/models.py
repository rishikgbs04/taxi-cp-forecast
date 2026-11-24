"""Baselines and learned models. Every model exposes fit(df_train) and predict(df) -> trips.

`df` frames come from features.build_features (long format, one row per date x segment).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from features import design_matrix


class SeasonalNaive:
    """y_hat(t) = y(t - 7*ceil(h/7)): same weekday, most recent observed week."""
    name = "Seasonal naive"
    needs_features = False

    def __init__(self, h):
        self.k = 7 * int(np.ceil(h / 7))

    def fit(self, df):
        return self

    def predict(self, df, wide):
        return np.array([wide.at[d - pd.Timedelta(days=self.k), s] for d, s in zip(df["date"], df["segment"])])


class WeekdayClimatology:
    """Frozen training-period mean per (segment, weekday). The 'learned level' baseline."""
    name = "Weekday mean"
    needs_features = False

    def fit(self, df):
        self.tab = df.groupby(["segment", "dow"])["y"].mean()
        return self

    def predict(self, df, wide=None):
        return self.tab.reindex(pd.MultiIndex.from_arrays([df["segment"], df["dow"]])).to_numpy()


class _Learned:
    needs_features = True
    one_hot = True

    policy = False  # add the post-congestion-pricing indicator as a feature
    extra = ()      # extra calendar columns (e.g. features.HOLIDAY_V2)
    drop = ()       # feature groups removed for ablations (features.FEATURE_GROUPS)

    def _design(self, df):
        return design_matrix(df, self.one_hot, self.policy, self.extra, self.drop)

    def _X(self, df):
        X = self._design(df)
        if hasattr(self, "cols"):
            X = X.reindex(columns=self.cols, fill_value=0.0)
        return X

    def _to_trips(self, df, pred):
        trips = np.exp(pred + (df["ref"].to_numpy() if self.normalize else 0.0))
        return np.maximum(trips - df["log_shift"].to_numpy(), 0.0) if "log_shift" in df else trips


class RidgeModel(_Learned):
    def __init__(self, alpha=1.0, normalize=False, label=None, policy=False, extra=(), drop=()):
        self.alpha, self.normalize, self.policy = alpha, normalize, policy
        self.extra, self.drop = tuple(extra), tuple(drop)
        self.name = label or ("Ridge (level-normalized)" if normalize else "Ridge")

    def fit(self, df):
        X = self._design(df)
        self.cols = list(X.columns)
        self.sc = StandardScaler().fit(X)
        self.m = Ridge(alpha=self.alpha).fit(self.sc.transform(X), df["target"])
        return self

    def predict(self, df, wide=None):
        return self._to_trips(df, self.m.predict(self.sc.transform(self._X(df))))


class LGBMModel(_Learned):
    one_hot = False

    def __init__(self, normalize=False, label=None, policy=False, extra=(), drop=(), **params):
        self.normalize, self.policy = normalize, policy
        self.extra, self.drop = tuple(extra), tuple(drop)
        self.params = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
        self.params.update(params)
        self.name = label or ("LightGBM (level-normalized)" if normalize else "LightGBM")

    def fit(self, df):
        X = self._design(df)
        self.cols = list(X.columns)
        self.m = lgb.LGBMRegressor(**self.params).fit(X, df["target"])
        return self

    def predict(self, df, wide=None):
        return self._to_trips(df, self.m.predict(self._X(df)))
