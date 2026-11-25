"""Finish Gate 4: contrasts, Holm decisions, zone coverage and pseudo-cutoffs.

Run `python src/g4_complete.py`. Existing yearly forecasts and tuning are
reused. All outputs are new g4_* files; the September holdout is never read.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from coverage_simulation import simulate
from data import RESULTS
from e1_transitions import ArmWindow, HORIZONS, arm_event_windows, fit_arm, protocol_windows
from experiments import model_zoo
from g4_inference import (METRICS, PRIMARY_MODELS, contrast, daily_components, decision,
                          holm_intervals, scores)
from g4_transitions import SELECTION, load_selection, validate_units
from ingest_tlc import RULES
from panel import PROCESSED, load_panel

TABLES = RESULTS / "tables"
FORECASTS = TABLES / "g4_transition_predictions.parquet"
OUTPUTS = ("g4_contrasts.csv", "g4_primary_decisions.csv", "g4_zone_coverage.csv",
           "g4_zone_coverage_runs.csv", "g4_pseudo_cutoffs.csv", "g4_pseudo_protocol.csv",
           "g4_completion_metadata.json")
PSEUDO_STARTS = ("2023-12-24", "2023-12-31")
BLOCKS = (28, 7)


def seed_for(seed, *key):
    digest = hashlib.sha256(json.dumps([seed, *key]).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def load_components(selection):
    """Read and validate one saved fit at a time, retaining calendar outages."""
    metadata = json.loads((TABLES / "g4_transition_fit_metadata.json").read_text())
    if metadata["selection_sha256"] != hashlib.sha256(SELECTION.read_bytes()).hexdigest():
        raise ValueError("Saved forecasts used a different tuning selection")
    if (metadata["units"] != selection["units"] or
            metadata["exposure_groups"] != selection["exposure_groups"]):
        raise ValueError("Saved forecast units/exposure differ from tuning")
    components = {}
    source = pq.ParquetFile(FORECASTS)
    for i in range(source.num_row_groups):
        frame = source.read_row_group(i).to_pandas()
        keys = frame[["rule", "h", "model", "arm_year"]].drop_duplicates()
        if len(keys) != 1:
            raise ValueError("Each forecast row group must contain exactly one frozen fit")
        rule, h, model, year = keys.iloc[0]
        key = (str(rule), int(h), str(model), int(year))
        if key in components:
            raise ValueError("Duplicate frozen fit in saved forecasts")
        window = protocol_windows(int(h))[int(year)]
        if not np.array_equal(frame.event_day, (frame.date - window.first_target).dt.days + 1):
            raise ValueError("Saved event days must preserve calendar positions")
        components[key] = daily_components(frame, window.target_dates(), selection["exposure_groups"])
    models = [m.name for m, _ in model_zoo(1, selection)]
    expected = set(itertools.product(RULES, HORIZONS, models, (2023, 2024, 2025, 2026)))
    if set(components) != expected or source.metadata.num_rows != metadata["prediction_rows"]:
        raise ValueError("Incomplete rule/horizon/model/year forecast grid")
    return components


def infer_pair(control, treatment, identity, resamples=2000, seed=20261124, events=True):
    """Point and interval rows for one contrast, plus primary-cell draws."""
    n = len(control)
    if n != len(treatment):
        raise ValueError("Contrasts require equal calendar spans")
    windows = [("all", 0, n)]
    if events:
        windows += [(f"days {a}-{min(b, n)}", a - 1, min(b, n))
                    for a, b in ((1, 7), (8, 28), (29, 90), (91, 364)) if a <= n]
    rows, primary = [], {}
    for label, start, end in windows:
        a, b = control[start:end], treatment[start:end]
        point_a, point_b = scores(a.sum(axis=0)), scores(b.sum(axis=0))
        for block in BLOCKS:
            point, bounds, draws = contrast(a, b, block, resamples,
                                           seed_for(seed, *identity.values(), label, block))
            for j, metric in enumerate(METRICS):
                lo, hi = bounds[:, j]
                primary_cell = (identity.get("comparison") == "main" and identity["rule"] == "inclusive"
                                and identity["h"] == 1 and identity["model"] in PRIMARY_MODELS
                                and label == "all" and metric in ("H1_WAPE", "H2_WAPE"))
                rows.append({**identity, "window": label, "calendar_days": len(a), "block_days": block,
                             "metric": metric, "control_score": point_a[j], "treatment_score": point_b[j],
                             "estimate": point[j], "lo": lo, "hi": hi,
                             "resamples": resamples if draws is not None else 0,
                             "ci_status": "estimated" if draws is not None else "point_only_under_28_days",
                             "few_blocks": len(a) // block < 4,
                             "primary_cell": primary_cell,
                             "decision_unadjusted": decision(lo, hi),
                             "decision": "pending_holm" if primary_cell else "secondary"})
                if primary_cell:
                    primary[(identity["model"], metric, block)] = draws[:, j]
    return rows, primary


def annual_contrasts(components, resamples=2000, seed=20261124):
    rows, draws = [], {}
    models = sorted({key[2] for key in components})
    comparisons = (("main", 2024, 2025, 364), ("historical_sensitivity", 2023, 2024, 364),
                   ("matched_2023_2024", 2023, 2024, 240), ("matched_2024_2025", 2024, 2025, 240),
                   ("post_policy_descriptive", 2025, 2026, 240))
    for rule, h, model in itertools.product(RULES, HORIZONS, models):
        for comparison, control_year, treatment_year, n in comparisons:
            identity = {"comparison": comparison, "rule": rule, "h": h, "model": model,
                        "control_year": control_year, "treatment_year": treatment_year}
            result, primary = infer_pair(components[rule, h, model, control_year][:n],
                                         components[rule, h, model, treatment_year][:n], identity, resamples, seed)
            rows.extend(result)
            draws.update(primary)
    table = pd.DataFrame(rows)
    for block in BLOCKS:
        order = [(model, metric, block) for model in PRIMARY_MODELS for metric in ("H1_WAPE", "H2_WAPE")]
        adjusted = holm_intervals(np.column_stack([draws[key] for key in order]))
        for i, (model, metric, _) in enumerate(order):
            mask = table.primary_cell & (table.model == model) & (table.metric == metric) & (table.block_days == block)
            if mask.sum() != 1:
                raise ValueError("Exactly four primary cells per block sensitivity are required")
            for column, values in adjusted.items():
                table.loc[mask, column] = values[i]
            table.loc[mask, "decision"] = decision(adjusted["adjusted_lo"][i], adjusted["adjusted_hi"][i],
                                                   adjusted["lo_open"][i], adjusted["hi_open"][i])
    return table


def zone_coverage(components, simulations=500, resamples=2000, seed=20261124):
    """Pre-recording-change 2024 empirical null, both primary models/all rules/horizons."""
    summaries, trials = [], []
    # Jan 7-Dec 28: exclusively pre-policy, before the Dec 30 recording change.
    dates = protocol_windows(1)[2024].target_dates()
    keep = dates < pd.Timestamp("2024-12-29")
    for rule, h, model in itertools.product(RULES, HORIZONS, PRIMARY_MODELS):
        values = components[rule, h, model, 2024][keep]
        # Reuse the independently tested simulator: all / inside / outside.
        values = values[:, np.r_[0:6, 9:12]]
        summary, runs = simulate(values, simulations=simulations, resamples=resamples,
                                 seed=seed_for(seed, "coverage", rule, h, model))
        for frame in (summary, runs):
            frame["rule"], frame["h"], frame["model"] = rule, h, model
        summaries.append(summary)
        trials.append(runs)
        print(f"Zone coverage complete: {rule}, h={h}, {model}", flush=True)
    return pd.concat(summaries, ignore_index=True), pd.concat(trials, ignore_index=True)


def pseudo_cutoffs(selection, resamples=2000, seed=20261124):
    """Two matched 364-day pre-policy comparisons; retrospective diagnostics."""
    rows, plans = [], []
    for rule in RULES:
        wide, groups = load_panel(rule, "zone")
        validate_units(wide, groups, selection)
        for h, target in itertools.product(HORIZONS, PSEUDO_STARTS):
            treatment_window = ArmWindow(target, h)
            control_window = ArmWindow(pd.Timestamp(target) - pd.Timedelta(days=364), h)
            if treatment_window.target_end >= pd.Timestamp("2024-12-29"):
                raise ValueError("Pseudo-cutoff targets must end before December 29, 2024")
            for model_name in PRIMARY_MODELS:
                values = []
                for arm, window in (("control", control_window), ("treatment", treatment_window)):
                    model, kind = next((m, k) for m, k in model_zoo(h, selection) if m.name == model_name)
                    if hasattr(model, "params"):
                        model.params["n_jobs"] = 1
                    prediction = fit_arm(wide.loc[:window.target_end], window, model,
                                         use_lags=kind != "calendar", log1p=True)
                    values.append(daily_components(prediction, window.target_dates(), groups))
                    plans.append({"rule": rule, "h": h, "model": model_name, "cutoff": target, "arm": arm,
                                  "train_start": window.train_start, "train_end": window.train_end,
                                  "target_start": window.first_target, "target_end": window.target_end,
                                  "target_days": 364, "scored_days": prediction.date.nunique(),
                                  "prediction_rows": len(prediction), "retrospective_tuning": True})
                identity = {"comparison": "pre_policy_pseudo", "rule": rule, "h": h, "model": model_name,
                            "cutoff": target, "control_year": control_window.first_target.year,
                            "treatment_year": treatment_window.first_target.year}
                result, _ = infer_pair(*values, identity, resamples, seed, events=False)
                rows.extend(result)
            print(f"Pseudo-cutoff complete: {rule}, h={h}, {target}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(plans)


def run(output_dir=None, simulations=500, resamples=2000, seed=20261124):
    if simulations < 2 or resamples < 2:
        raise ValueError("Require at least two simulations and resamples")
    root = Path(output_dir) if output_dir is not None else TABLES
    if any((root / name).exists() for name in OUTPUTS):
        raise FileExistsError("Gate 4 completion outputs already exist; preserve them before rerunning")
    selection = load_selection()
    components = load_components(selection)
    print("Validated all saved yearly forecasts; computing contrasts", flush=True)
    table = annual_contrasts(components, resamples, seed)
    primary = table[table.primary_cell].copy()
    # Exercise the oldest required history before spending time on calibration.
    pseudo, plans = pseudo_cutoffs(selection, resamples, seed)
    coverage, runs = zone_coverage(components, simulations, resamples, seed)
    source_hash = hashlib.sha256((PROCESSED / "zone_day.parquet").read_bytes()).hexdigest()
    if source_hash != selection["source_sha256"]:
        raise ValueError("Pseudo-cutoff panel must match the tuning source")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="g4-complete-", dir=root) as directory:
        stage = Path(directory)
        for name, frame in zip(OUTPUTS[:-1], (table, primary, coverage, runs, pseudo, plans)):
            frame.to_csv(stage / name, index=False)
        metadata = {"seed": seed, "resamples": resamples, "coverage_simulations": simulations,
                    "inference_blocks": list(BLOCKS), "contrast_rows": len(table), "primary_cells": 4,
                    "primary_block": 28, "margin": 0.02, "pseudo_cutoffs": list(PSEUDO_STARTS),
                    "forecasts_sha256": hashlib.sha256(FORECASTS.read_bytes()).hexdigest(),
                    "selection_sha256": hashlib.sha256(SELECTION.read_bytes()).hexdigest(),
                    "processed_source_sha256": source_hash,
                    "intervals": "95% percentile, independent arms, joint unit day draws; zero outage slots retained",
                    "primary_adjustment": "four cells only; two-sided Holm p-values; compatible directional Holm bounds at alpha/2 per tail",
                    "bounds_reference": "https://doi.org/10.1002/sim.3338",
                    "open_zero_bounds": "a zero lower/upper marked open excludes zero; do not read it as a closed interval",
                    "bootstrap_pvalues": "percentile sign-tail Monte Carlo tests with +1 correction; approximate, not exact randomization tests",
                    "coverage_scope": "24 pre-policy zone calibrations: four rules, three horizons, two primary models; unadjusted marginal intervals",
                    "coverage_dates": ["2024-01-07", "2024-12-28"],
                    "coverage_limit": "conditional empirical-null generator; does not validate familywise Holm coverage or year-to-year variation",
                    "pseudo_limit": "two highly overlapping annual cutoffs; retrospective October 2023 tuning overlaps control targets; descriptive, not independent null replications",
                    "decision_limit": "nominal protocol decisions remain provisional where empirical coverage is inadequate",
                    "holdout": "September 2026 never opened, downloaded or scored",
                    "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}}
        (stage / OUTPUTS[-1]).write_text(json.dumps(metadata, indent=2) + "\n")
        for name in OUTPUTS:
            (stage / name).rename(root / name)
    print("Gate 4 contrasts, decisions, coverage and pseudo-cutoffs saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=500)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()
    run(simulations=args.simulations, resamples=args.resamples, seed=args.seed)
