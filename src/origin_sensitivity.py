"""Measure sensitivity of frozen forecasts to the training-label cutoff.

Compare the former Jan 4 cutoff with the first target's h-step forecast origin,
holding features and saved E0 hyperparameters fixed. The former cutoff is a
retrospective diagnostic; it is not a deployable h-step forecasting strategy.
Outputs e2_origin_sensitivity.csv. WAPE/bias and their differences are fractions.
"""
import pandas as pd

from data import load_daily, POLICY_START
from evaluate import metrics, bootstrap_wape_diff
from experiments import FeatureCache, HORIZONS, TABLES, fit_predict, load_hparams


def main():
    load_hparams()
    fc = FeatureCache(load_daily())
    end = fc.wide.index.max()
    rows = []
    for h in HORIZONS:
        previous_end = POLICY_START - pd.Timedelta(days=1)
        corrected_end = POLICY_START - pd.Timedelta(days=h)
        test = {"wf": (POLICY_START, end)}
        previous = fit_predict(fc, h, (None, previous_end), test)
        corrected = fit_predict(fc, h, (None, corrected_end), test)
        for window, window_end in [("first 28 days", POLICY_START + pd.Timedelta(days=27)),
                                    ("full follow-up", end)]:
            for model in corrected.model.unique():
                a = previous[(previous.model == model) & (previous.date <= window_end)]
                b = corrected[(corrected.model == model) & (corrected.date <= window_end)]
                ma, mb = metrics(a.y, a.yhat), metrics(b.y, b.yhat)
                diff, lo, hi = bootstrap_wape_diff(a, b)
                rows.append({"model": model, "h": h, "window": window,
                             "start": POLICY_START, "end": window_end,
                             "days": b.date.nunique(), "previous_train_end": previous_end,
                             "corrected_train_end": corrected_end,
                             "unavailable_training_days_removed": h - 1,
                             "WAPE_previous": ma["WAPE"], "WAPE_corrected": mb["WAPE"],
                             "dWAPE": diff, "lo": lo, "hi": hi,
                             "Bias_previous": ma["Bias"], "Bias_corrected": mb["Bias"]})
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / "e2_origin_sensitivity.csv", index=False)
    print(result[["model", "h", "window", "WAPE_previous", "WAPE_corrected", "dWAPE"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
