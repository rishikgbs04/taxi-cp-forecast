#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python src/experiments.py
python src/figures.py
python src/report_numbers.py > results/tables/headline_numbers.txt
python src/origin_sensitivity.py
python src/event_time.py
python src/ablations.py       # E4
python src/normalization_ablation.py
python src/error_analysis.py  # E5
python src/iterate.py         # E6
python src/anomaly_iteration.py
python tests/test_ingest.py
python tests/test_forecast_origins.py
python tests/test_event_time.py
python tests/test_normalization_ablation.py
python tests/test_anomaly_iteration.py
python tests/test_panel.py
python tests/test_coverage_simulation.py
python tests/test_transitions.py
python tests/test_g4_tuning.py
python tests/test_g4_transitions.py
python tests/test_g4_inference.py
python tests/test_g4_calibration.py
python tests/test_g6.py
python tests/test_g5.py
python tests/test_g8.py
python tests/test_g4_report.py
