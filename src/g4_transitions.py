"""Fit Gate 4 frozen yearly arms using the saved October 2023 selection.

Run `python src/g4_transitions.py`. Writes zone-level forecasts, arm/event
metrics and fit provenance under new g4_transition_* names. No retuning,
H1/H2 contrasts, bootstrap inference or September holdout access occurs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data import RESULTS
from e1_transitions import (DESCRIPTIVE_END, HORIZONS, arm_event_windows, fit_arm,
                            protocol_windows)
from evaluate import metrics
from experiments import model_zoo
from g4_tuning import LGBM_GRID, RIDGE_ALPHAS
from ingest_tlc import RULES
from panel import GROUPS, OUTAGES, PROCESSED, load_panel

SELECTION = RESULTS / "tables" / "g4_selected_hparams.json"
OUTPUT_NAMES = ("g4_transition_predictions.parquet", "g4_transition_metrics.csv",
                "g4_transition_fit_protocol.csv", "g4_transition_fit_metadata.json")
ARM_ROLES = {2023: "historical_sensitivity", 2024: "control", 2025: "treatment",
             2026: "post_policy_descriptive"}


def load_selection(path=SELECTION):
    """Require the saved protocol selection; never fall back to legacy defaults."""
    selection = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {"rule": "inclusive", "unit": "zone", "log1p": True,
                "validation_start": "2023-10-01", "validation_end": "2023-10-31",
                "horizons": list(HORIZONS)}
    if any(selection.get(key) != value for key, value in expected.items()):
        raise ValueError("Selection must come from inclusive-zone October 2023 protocol tuning")
    for name in ("ridge_alpha", "lgbm_leaves", "lgbm_trees"):
        if type(selection.get(name)) is not int:
            raise ValueError(f"Missing or invalid saved setting: {name}")
    if (selection["ridge_alpha"] not in RIDGE_ALPHAS or
            (selection["lgbm_leaves"], selection["lgbm_trees"]) not in LGBM_GRID):
        raise ValueError("Saved settings are outside the protocol grid")
    units, groups = selection.get("units"), selection.get("exposure_groups")
    if (not isinstance(units, list) or not units or any(not isinstance(u, str) for u in units)
            or len(set(units)) != len(units) or not isinstance(groups, dict)
            or set(groups) != set(units) or set(groups.values()) != set(GROUPS)):
        raise ValueError("Saved selection requires unique units and all three exposure groups")
    return selection


def validate_units(wide, groups, selection):
    """Keep the tuned 2022-published unit definition identical across rules."""
    if list(wide.columns) != selection["units"] or groups != selection["exposure_groups"]:
        raise ValueError("Panel units/exposure must match the saved tuning panel for every rule")


def arm_metrics(predictions, window):
    """Pooled unit errors, per exposure group, over annual and matched spans.

    Matched descriptive metrics crop existing predictions to 240 event days;
    they never refit. Outage dates remain absent from scoring. No contrast or
    confidence interval is computed here.
    """
    year = int(predictions.arm_year.iloc[0])
    scopes = []
    if year != 2026:
        scopes.append(("annual", window))
    scopes.append(("matched_descriptive", protocol_windows(window.h, True)[year]))
    rows = []
    for scope, span in scopes:
        windows = [("all", span.first_target, span.target_end, span.target_days)]
        windows += [(w.window, w.start, w.end, w.days) for w in arm_event_windows(span).itertuples()]
        for label, start, end, calendar_days in windows:
            subset = predictions[predictions.date.between(start, end)]
            for group in ("all", *GROUPS):
                part = subset if group == "all" else subset[subset.exposure == group]
                if part.empty or part.y.sum() <= 0:
                    raise ValueError("Each scoring group/window requires a positive actual total")
                rows.append({"scope": scope, "window": label, "group": group,
                             "start": start, "end": end, "calendar_days": calendar_days,
                             "scored_days": part.date.nunique(), "units": part.segment.nunique(),
                             **metrics(part.y, part.yhat)})
    return pd.DataFrame(rows)


def fit_rule(wide, groups, selection, rule):
    """Yield one model/arm at a time to bound prediction storage in memory."""
    if rule not in RULES:
        raise ValueError(f"Unknown count rule: {rule}")
    validate_units(wide, groups, selection)
    # Only the processed panel is used; discard later dates before features.
    wide = wide.loc[:DESCRIPTIVE_END]
    settings = {key: selection[key] for key in ("ridge_alpha", "lgbm_leaves", "lgbm_trees")}
    for h in HORIZONS:
        for year, window in protocol_windows(h).items():
            for model, kind in model_zoo(h, settings):
                if hasattr(model, "params"):
                    model.params["n_jobs"] = 1
                prediction = fit_arm(wide, window, model, use_lags=kind != "calendar", log1p=True)
                prediction = prediction.assign(rule=rule, arm_year=year, arm_role=ARM_ROLES[year],
                                               exposure=lambda p: p.segment.map(groups),
                                               event_day=lambda p: (p.date - window.first_target).dt.days + 1)
                training_dates = pd.date_range(window.train_start, window.train_end).difference(OUTAGES)
                target_dates = window.target_dates().difference(OUTAGES)
                record = {"rule": rule, "arm_year": year, "arm_role": ARM_ROLES[year],
                          "h": h, "model": model.name, "feature_kind": kind, "log1p": True,
                          "train_start": window.train_start, "train_end": window.train_end,
                          "last_training_label": training_dates.max(), "train_calendar_days": 364,
                          "train_label_days": len(training_dates), "train_rows": len(training_dates) * len(groups),
                          "target_start": window.first_target, "target_end": window.target_end,
                          "target_calendar_days": window.target_days, "scored_days": len(target_dates),
                          "prediction_rows": len(prediction), "units": len(groups), **settings,
                          "settings_source": "g4_selected_hparams.json; no retuning",
                          "temporal_caveat": ("October 2023 tuning overlaps this historical sensitivity evaluation"
                                              if year == 2023 else "")}
                summary = arm_metrics(prediction, window)
                for key in ("rule", "arm_year", "arm_role", "h", "model"):
                    summary[key] = record[key]
                yield prediction, record, summary
            print(f"Frozen arms complete: rule={rule}, h={h}, year={year}", flush=True)


def run(output_dir=None):
    """Stream forecasts to Parquet; publish outputs only after all fits succeed."""
    root = Path(output_dir) if output_dir is not None else RESULTS / "tables"
    existing = [name for name in OUTPUT_NAMES if (root / name).exists()]
    if existing:
        raise FileExistsError("Transition outputs already exist; preserve or move them before rerunning: " +
                              ", ".join(existing))
    selection = load_selection()
    source = PROCESSED / "zone_day.parquet"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != selection.get("source_sha256"):
        raise ValueError("Processed panel differs from the saved tuning source; reconcile data provenance first")
    root.mkdir(parents=True, exist_ok=True)
    # Stage the whole set, so failed fits cannot leave apparently complete outputs.
    with tempfile.TemporaryDirectory(prefix="g4-fit-", dir=root) as directory:
        staging = Path(directory)
        plans, summaries, rows, writer = [], [], 0, None
        try:
            for rule in RULES:
                wide, groups = load_panel(rule, "zone")
                for prediction, plan, summary in fit_rule(wide, groups, selection, rule):
                    # Dictionary encoding and zstd keep the complete forecast panel compact.
                    table = pa.Table.from_pandas(prediction, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(staging / OUTPUT_NAMES[0], table.schema, compression="zstd")
                    writer.write_table(table)
                    rows += len(prediction)
                    plans.append(plan)
                    summaries.append(summary)
        finally:
            if writer is not None:
                writer.close()
        pd.DataFrame(plans).to_csv(staging / OUTPUT_NAMES[2], index=False)
        pd.concat(summaries, ignore_index=True).to_csv(staging / OUTPUT_NAMES[1], index=False)
        metadata = {"scope": "frozen arm forecasts and metrics only; no H1/H2 contrasts or inference",
                    "count_rules": list(RULES), "horizons": list(HORIZONS),
                    "arm_roles": ARM_ROLES, "units": selection["units"],
                    "exposure_groups": selection["exposure_groups"], "fits": len(plans),
                    "prediction_rows": rows, "source": "data/processed/zone_day.parquet",
                    "source_sha256": source_hash,
                    "selection_sha256": hashlib.sha256(SELECTION.read_bytes()).hexdigest(),
                    "selected_settings": {k: selection[k] for k in ("ridge_alpha", "lgbm_leaves", "lgbm_trees")},
                    "selection_validation": ["2023-10-01", "2023-10-31"],
                    "sensitivity_caveat": "2023 arm is retrospective: October 2023 tuning overlaps its targets",
                    "descriptive": "2026 ends August 31; all earlier arms also reported at 240 days without refitting",
                    "outages": "repaired as lag inputs; excluded as training/scoring labels; event days retain gaps",
                    "features": "original features, log1p; no holiday-v2 or realized weather",
                    "holdout": "September 2026 not opened or scored",
                    "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                    "pandas": pd.__version__, "pyarrow": pa.__version__}}
        (staging / OUTPUT_NAMES[3]).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for name in OUTPUT_NAMES:
            (staging / name).rename(root / name)
    print(f"Saved {len(plans)} frozen model fits and {rows} forecast rows to {root}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
