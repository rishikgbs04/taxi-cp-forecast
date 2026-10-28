#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python src/experiments.py
python src/figures.py
python src/report_numbers.py > results/tables/headline_numbers.txt
python tests/test_ingest.py
