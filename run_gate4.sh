#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Reuse saved tuning and yearly arms; no legacy pipeline or holdout access.
python src/g4_complete.py
python src/g4_report.py
