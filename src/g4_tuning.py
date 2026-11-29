"""Gate 4: tune once on October 2023, using the inclusive zone panel.

Run `python src/g4_tuning.py` after building the raw daily panels. This writes
new g4_* outputs only; existing selections are reused rather than silently
retuned. September 2026 is never loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from data import RESULTS
from e1_transitions import ArmWindow, HORIZONS, prepare_arm
from evaluate import metrics
from models import LGBMModel, RidgeModel
from panel import PROCESSED, load_panel

RIDGE_ALPHAS = (10, 100, 300, 1000, 3000, 10000)
LGBM_GRID = tuple((leaves, trees) for leaves in (7, 15, 31) for trees in (200, 400))
VALIDATION_START = pd.Timestamp("2023-10-01")
VALIDATION_END = pd.Timestamp("2023-10-31")
PREFIX = "g4_tuning"
OUTPUT_NAMES = (f"{PREFIX}.csv", f"{PREFIX}_protocol.csv", "g4_selected_hparams.json")


def tune(wide):
    """Return candidate scores, one shared setting per family, and fit dates.

    All candidates use 364 calendar days of training labels, matching the
    frozen-arm design. WAPE is pooled over units in each validation case, then
    averaged equally over the three horizons and two normalization variants.
    No observations after October 31 enter features, fitting or selection.
    """
    wide = wide.loc[:VALIDATION_END]
    rows, plans = [], []
    for h in HORIZONS:
        window = ArmWindow(VALIDATION_START, h, target_days=31)
        for normalize in (False, True):
            train, validation = prepare_arm(wide, window, normalize=normalize, log1p=True)
            plans.append({"h": h, "normalize": normalize, "rule": "inclusive", "unit": "zone",
                          "log1p": True, "train_start": window.train_start,
                          "train_end": window.train_end, "train_calendar_days": 364,
                          "train_label_days": train.date.nunique(), "train_rows": len(train),
                          "validation_start": VALIDATION_START, "validation_end": VALIDATION_END,
                          "validation_days": validation.date.nunique(), "validation_rows": len(validation),
                          "units": len(wide.columns)})
            candidates = [("ridge", str(alpha), RidgeModel(alpha=alpha, normalize=normalize))
                          for alpha in RIDGE_ALPHAS]
            candidates += [("lgbm", f"{leaves}/{trees}",
                            LGBMModel(num_leaves=leaves, n_estimators=trees,
                                      normalize=normalize, n_jobs=1)) for leaves, trees in LGBM_GRID]
            for family, parameter, model in candidates:
                model.fit(train)
                forecast = np.asarray(model.predict(validation, wide), dtype=float)
                if (forecast.shape != (len(validation),) or not np.isfinite(forecast).all()
                        or (forecast < 0).any()):
                    raise ValueError("Tuning requires one finite nonnegative forecast per validation row")
                rows.append({"family": family, "parameter": parameter, "normalize": normalize,
                             "h": h, **metrics(validation.y, forecast)})
            print(f"October 2023 tuning: h={h}, normalize={normalize} complete", flush=True)
    scores = pd.DataFrame(rows)
    # Group order follows the declared grid: exact ties prefer its first entry.
    average = scores.groupby(["family", "parameter"], sort=False).WAPE.mean()
    leaves, trees = average["lgbm"].idxmin().split("/")
    selected = {"ridge_alpha": int(average["ridge"].idxmin()),
                "lgbm_leaves": int(leaves), "lgbm_trees": int(trees)}
    return scores, selected, pd.DataFrame(plans)


def run(output_dir=None):
    """Persist an auditable selection once; refuse to overwrite tuning outputs."""
    root = Path(output_dir) if output_dir is not None else RESULTS / "tables"
    existing = [name for name in OUTPUT_NAMES if (root / name).exists()]
    if existing:
        raise FileExistsError("Tuning outputs already exist; reuse the saved selection: " + ", ".join(existing))
    # load_panel selects fixed units from 2022 published counts, across all rules.
    # The processed source is separate from the holdout; tune truncates it to October 2023.
    source = PROCESSED / "zone_day.parquet"
    if not source.exists():
        raise FileNotFoundError("Missing data/processed/zone_day.parquet; download and build TLC panels first")
    wide, groups = load_panel("inclusive", "zone")
    scores, selected, plans = tune(wide)
    payload = {**selected, "rule": "inclusive", "unit": "zone", "log1p": True,
               "validation_start": str(VALIDATION_START.date()),
               "validation_end": str(VALIDATION_END.date()), "horizons": list(HORIZONS),
               "ridge_grid": list(RIDGE_ALPHAS), "lgbm_grid": [list(pair) for pair in LGBM_GRID],
               "selection": "minimum mean pooled WAPE across horizons and normalization variants; grid-order ties",
               "training": "364 calendar days ending at October 1 minus horizon; outage labels excluded",
               "units": list(wide.columns), "exposure_groups": groups,
               "source": source.relative_to(RESULTS.parent).as_posix(),
               "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "pandas": pd.__version__}}
    root.mkdir(parents=True, exist_ok=True)
    scores.to_csv(root / OUTPUT_NAMES[0], index=False)
    plans.to_csv(root / OUTPUT_NAMES[1], index=False)
    (root / OUTPUT_NAMES[2]).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Gate 4 October 2023 selection:", selected)
    return selected


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
